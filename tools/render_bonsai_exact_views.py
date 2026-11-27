import argparse, sys
from pathlib import Path
import torch
import torchvision
ROOT=Path(__file__).resolve().parents[1]
GS_REPO=ROOT.parent/'gaussian-splatting'
sys.path.insert(0,str(GS_REPO))
from scene import Scene
from scene.gaussian_model import GaussianModel
from arguments import ModelParams, PipelineParams
from tools.render_bonsai_reference_depths import make_camera

def render_rgb(camera, gaussians, background):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    import math
    fields=set(GaussianRasterizationSettings._fields)
    kwargs={
      'image_height':int(camera.image_height),'image_width':int(camera.image_width),
      'tanfovx':math.tan(camera.FoVx*0.5),'tanfovy':math.tan(camera.FoVy*0.5),
      'bg':background,'scale_modifier':1.0,'viewmatrix':camera.world_view_transform,
      'projmatrix':camera.full_proj_transform,'sh_degree':gaussians.active_sh_degree,
      'campos':camera.camera_center,'prefiltered':False,'debug':False}
    if 'antialiasing' in fields: kwargs['antialiasing']=False
    if 'filter_variance' in fields: kwargs['filter_variance']=0.0
    if 'alpha_threshold' in fields: kwargs['alpha_threshold']=0.0
    if 'coverage_floor' in fields: kwargs['coverage_floor']=False
    settings=GaussianRasterizationSettings(**kwargs)
    rasterizer=GaussianRasterizer(raster_settings=settings)
    means2d=torch.zeros_like(gaussians.get_xyz)
    rendering,_,_=rasterizer(means3D=gaussians.get_xyz,means2D=means2d,shs=gaussians.get_features,opacities=gaussians.get_opacity,scales=gaussians.get_scaling,rotations=gaussians.get_rotation)
    return rendering.clamp(0,1)

def main():
    ap=argparse.ArgumentParser()
    model=ModelParams(ap,sentinel=False); pipeline=PipelineParams(ap)
    ap.add_argument('--camera_indices',nargs='+',type=int,default=[0,30,60,90,120])
    ap.add_argument('--output_dir',type=Path,required=True)
    ap.add_argument('--iteration',type=int,default=-1)
    args=ap.parse_args(); model_args=model.extract(args); pipeline_args=pipeline.extract(args); model_args.pipeline=pipeline_args; model_args.iteration=args.iteration
    with torch.no_grad():
        gaussians=GaussianModel(model_args.sh_degree); scene=Scene(model_args,gaussians,load_iteration=model_args.iteration,shuffle=False)
        cams=scene.getTrainCameras(); background=torch.tensor([0.,0.,0.],dtype=torch.float32,device='cuda')
        args.output_dir.mkdir(parents=True,exist_ok=True)
        for idx in args.camera_indices:
            cam=cams[idx]; c=make_camera(cam,cam.image_width,cam.image_height); img=render_rgb(c,gaussians,background)
            torchvision.utils.save_image(img,args.output_dir/f'render_{idx:03d}.png')
            print('rendered',idx,cam.image_name)
if __name__=='__main__': main()
