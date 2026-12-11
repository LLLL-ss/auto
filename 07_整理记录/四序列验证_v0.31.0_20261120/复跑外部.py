from pathlib import Path
R=Path(__file__).resolve().parent
import argparse,os,subprocess,sys
p=argparse.ArgumentParser(description='重新执行本版本的离线外部实验；默认不覆盖任何已有分组。先复制整个证据目录再使用 --overwrite。')
p.add_argument('arm',choices=['baseline','focal_only','intrinsics_only','geometry','fixed_nominal','fixed_fx','fixed_K','fixed_K_height']);p.add_argument('--overwrite',action='store_true');args=p.parse_args()
k=R/'KITTI'; arm=args.arm
if (k/arm).exists() and not args.overwrite:p.error('输出分组已存在；请复制实验目录，在副本执行 --overwrite')
if arm.startswith('fixed_') and (k/'no_estimates').exists():p.error('固定地平线实验要求 no_estimates 路径不存在')
env=dict(os.environ);env.update(PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',RUN_LABEL=arm,EXPECT_VERSION='0.30.0+r1' if arm=='baseline' else '0.31.0',FIX_HORIZON='1' if arm.startswith('fixed_') else '0',WITHOUT_RANGE_HEIGHT='1' if arm in ('intrinsics_only','fixed_K') else '0',EVAL_CONFIG='configs/kitti_20110926_cam02_ground.yaml' if arm in ('intrinsics_only','geometry','fixed_K','fixed_K_height') else 'configs/kitti_20110926_cam02.yaml')
subprocess.run([sys.executable,'-u',str(k/'external.py')]+([] if arm=='fixed_nominal' else ['--official-fx']),env=env,check=True);subprocess.run([sys.executable,str(k/'evaluate.py'),str(k/arm)],check=True)
