#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False, opacity_cull_threshold=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing,
        filter_variance=pipe.raster_filter_variance,
        alpha_threshold=pipe.raster_alpha_threshold,
        coverage_floor=pipe.coverage_floor,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    all_means3D = pc.get_xyz
    frustum_mask = rasterizer.markVisible(all_means3D)
    cull_threshold = pipe.opacity_cull_threshold if opacity_cull_threshold is None else opacity_cull_threshold

    if pc.uses_opacity_sh:
        directions = all_means3D - viewpoint_camera.camera_center.unsqueeze(0)
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
        opacity_logits = eval_sh(
            pc.active_sh_degree,
            pc.get_opacity_features.transpose(1, 2),
            directions,
        )
        view_opacity = pc.opacity_activation(opacity_logits)
        opacity_mask = view_opacity.squeeze(-1) >= cull_threshold
    else:
        view_opacity = pc.get_opacity
        opacity_mask = view_opacity.squeeze(-1) >= cull_threshold

    render_mask = frustum_mask & opacity_mask
    render_indices = render_mask.nonzero(as_tuple=True)[0]
    means3D = all_means3D[render_indices]
    means2D = screenspace_points[render_indices]
    opacity = view_opacity[render_indices]

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)[render_indices]
    else:
        scales = pc.get_scaling[render_indices]
        rotations = pc.get_rotation[render_indices]

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features[render_indices].transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (means3D - viewpoint_camera.camera_center.unsqueeze(0))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh:
                dc, shs = pc.get_features_dc[render_indices], pc.get_features_rest[render_indices]
            else:
                shs = pc.get_features[render_indices]
    else:
        colors_precomp = override_color
        if override_color.ndim > 1 and override_color.shape[0] == all_means3D.shape[0]:
            colors_precomp = override_color[render_indices]

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if render_indices.numel() == 0:
        rendered_image = bg_color[:, None, None].expand(
            -1, raster_settings.image_height, raster_settings.image_width
        ).clone() + all_means3D.sum() * 0.0
        candidate_radii = torch.empty((0,), dtype=all_means3D.dtype, device=all_means3D.device)
        depth_image = torch.zeros(
            (1, raster_settings.image_height, raster_settings.image_width),
            dtype=all_means3D.dtype,
            device=all_means3D.device,
        )
    elif separate_sh:
        rendered_image, candidate_radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            dc = dc,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
    else:
        rendered_image, candidate_radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        
    radii = torch.zeros((all_means3D.shape[0],), dtype=candidate_radii.dtype, device=candidate_radii.device)
    radii = radii.index_copy(0, render_indices, candidate_radii)

    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = rendered_image.clamp(0, 1)
    out = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth" : depth_image,
        "gaussian_counts": {
            "total": all_means3D.shape[0],
            "frustum_visible": int(frustum_mask.sum().item()),
            "opacity_pass": int(opacity_mask.sum().item()),
            "render_candidates": int(render_mask.sum().item()),
            "rasterized": int((candidate_radii > 0).sum().item()),
            "opacity_culled_in_frustum": int((frustum_mask & ~opacity_mask).sum().item()),
        },
        "opacity_cull_threshold": cull_threshold,
        "raster_filter_variance": pipe.raster_filter_variance,
        "raster_alpha_threshold": pipe.raster_alpha_threshold,
        "coverage_floor": pipe.coverage_floor,
        "uses_opacity_sh": pc.uses_opacity_sh,
        }
    
    return out
