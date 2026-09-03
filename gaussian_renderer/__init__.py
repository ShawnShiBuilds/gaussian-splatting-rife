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
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer, hermite_super_resolution
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False):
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
        antialiasing=pipe.antialiasing
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh:
                dc, shs = pc.get_features_dc, pc.get_features_rest
            else:
                shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if separate_sh:
        rendered_image, radii, depth_image = rasterizer(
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
        rendered_image, radii, depth_image = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        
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
        "depth" : depth_image
        }
    
    return out

def render_super_resolved(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scale=4,
    scaling_modifier=1.0,
    separate_sh=False,
    override_color=None,
    use_trained_exp=False,
    depth_threshold=0.10,
    opacity_threshold=0.30,
    debug_aux=False,
):
    """Render at reduced resolution and reconstruct on the GPU with Hermite SR."""
    if torch.is_grad_enabled():
        raise RuntimeError("render_super_resolved is inference-only")
    if scale not in (2, 4):
        raise ValueError("scale must be 2 or 4")

    target_height = int(viewpoint_camera.image_height)
    target_width = int(viewpoint_camera.image_width)
    lowres_height = (target_height + scale - 1) // scale
    lowres_width = (target_width + scale - 1) // scale
    virtual_height = lowres_height * scale
    virtual_width = lowres_width * scale
    crop_top = (virtual_height - target_height) // 2
    crop_left = (virtual_width - target_width) // 2

    # Map the target camera into the slightly larger virtual canvas used when
    # a target dimension is not divisible by the integer SR scale.
    projection = viewpoint_camera.full_proj_transform.clone()
    x_scale = target_width / virtual_width
    y_scale = target_height / virtual_height
    x_offset = (2 * crop_left - (virtual_width - target_width)) / virtual_width
    y_offset = (2 * crop_top - (virtual_height - target_height)) / virtual_height
    projection[:, 0] = (
        x_scale * projection[:, 0] + x_offset * projection[:, 3]
    )
    projection[:, 1] = (
        y_scale * projection[:, 1] + y_offset * projection[:, 3]
    )
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5) / x_scale
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5) / y_scale

    raster_settings = GaussianRasterizationSettings(
        image_height=lowres_height,
        image_width=lowres_width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=projection,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    shs = None
    colors_precomp = None
    if override_color is not None:
        colors_precomp = override_color
    elif pipe.convert_SHs_python:
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
        direction = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)
        direction = direction / direction.norm(dim=1, keepdim=True)
        colors_precomp = torch.clamp_min(
            eval_sh(pc.active_sh_degree, shs_view, direction) + 0.5,
            0.0,
        )
    elif separate_sh:
        shs = torch.cat((pc.get_features_dc, pc.get_features_rest), dim=1)
    else:
        shs = pc.get_features

    rendered, lowres, radii, depth, screen_gradient, opacity = rasterizer.forward_sr(
        means3D=pc.get_xyz,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=pc.get_opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        scale=scale,
        depth_threshold=depth_threshold,
        opacity_threshold=opacity_threshold,
    )

    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        lowres = torch.matmul(lowres.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1)
        lowres = lowres + exposure[:3, 3, None, None]
        gradient_x = torch.matmul(
            screen_gradient[:3].permute(1, 2, 0), exposure[:3, :3]
        ).permute(2, 0, 1)
        gradient_y = torch.matmul(
            screen_gradient[3:].permute(1, 2, 0), exposure[:3, :3]
        ).permute(2, 0, 1)
        screen_gradient = torch.cat((gradient_x, gradient_y), dim=0)
        rendered = hermite_super_resolution(
            lowres,
            screen_gradient,
            depth,
            opacity,
            scale=scale,
            depth_threshold=depth_threshold,
            opacity_threshold=opacity_threshold,
        )

    rendered = rendered[
        :,
        crop_top:crop_top + target_height,
        crop_left:crop_left + target_width,
    ]

    out = {
        "render": rendered.clamp(0, 1),
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
        "depth": depth,
    }
    if debug_aux:
        out.update({
            "render_lowres": lowres,
            "screen_gradient": screen_gradient,
            "opacity": opacity,
        })
    return out
