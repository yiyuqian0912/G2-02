#!/usr/bin/env python3
"""Export actual local-teacher residual rounds without source-position sampling."""
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/rind-teacher-example-numba')
os.environ.setdefault('MPLCONFIGDIR','/tmp/rind-assets-mpl')
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rind_assets_decomposition import _modules, recompute_teacher, sha256_file
from export_architecture_assets import scalar_png, mask_png

PROJECT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=int,default=8501)
    parser.add_argument('--view',type=int,default=3)
    parser.add_argument('--data-root',type=Path,default=PROJECT.parent/'Phase2_Multi_Source/data/raw/phase2-multi-source')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    _modules()
    from dataset_update import open_dataset
    from rind_phase2.regions import response_regions
    from layered_residual import minimum_positive_regions, trace_contribution, _constraints
    dataset=open_dataset(args.data_root)
    scene=dataset.get_scene(args.scene)
    window=np.asarray(scene['local_views'][args.view],np.int64)
    original=dataset.get_region(args.scene,*map(int,window))
    y=np.asarray(original['response'],np.float64);obstacle=np.asarray(original['obstacle'],bool)
    teacher=recompute_teacher(y,obstacle,window,scene)
    if teacher['status']!='complete':raise RuntimeError(teacher)
    out=(args.output or PROJECT/f'figures/teacher_peeling_scene{args.scene}_view{args.view}').resolve()
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'original_response.npy',y);np.save(out/'obstacle.npy',obstacle)
    np.save(out/'teacher_masks.npy',teacher['masks']);np.save(out/'teacher_strengths.npy',teacher['intensities'])
    scalar_png(out/'original_response.png',y,vmax=float(y.max()),invalid=obstacle,cmap='magma')
    residual=y.copy();rounds=[];tol=1e-12
    for i,(mask,a) in enumerate(zip(teacher['masks'],teacher['intensities']),1):
        regions=response_regions(residual,obstacle,window[:2],scene['obstacle_types'],scene['obstacle_params'],tolerance=tol)
        minimum,seeds=minimum_positive_regions(regions.values,tolerance=tol)
        seed=min(seeds,key=lambda rid:int(regions.pixels[rid][0]))
        trace=trace_contribution(regions.values,regions.neighbors,seed,tolerance=tol)
        positive,negative,unknown=_constraints(regions,trace,residual,obstacle,tol)
        np.testing.assert_array_equal(positive,mask)
        assert abs(a-minimum)<=tol
        before=residual.copy();removed=float(a)*mask;residual=before-removed
        assert float(residual[~obstacle].min())>=-tol
        residual[abs(residual)<=tol]=0
        np.savez_compressed(out/f'layer_{i:02d}_arrays.npz',residual_before=before,
            binary_mask=mask,strength=a,removed=removed,residual_after=residual,
            region_labels=regions.labels,unknown=unknown,negative=negative)
        for name,array in [('before',before),('removed',removed),('after',residual)]:
            scalar_png(out/f'layer_{i:02d}_{name}.png',array,vmax=float(y.max()),invalid=obstacle,cmap='magma')
        mask_png(out/f'layer_{i:02d}_mask.png',mask,obstacle)
        rounds.append({'layer':i,'strength':float(a),'seed_region':int(seed),
            'mask_free_area_fraction':float(mask.sum()/(~obstacle).sum()),'trace':trace,
            'minimum_residual_after':float(residual[~obstacle].min()),
            'maximum_residual_after':float(residual[~obstacle].max())})
    maximum_error=float(abs((teacher['masks']*teacher['intensities'][:,None,None]).sum(0)-y).max())
    assert maximum_error<=1e-9 and abs(residual).max()<=tol
    # Source truth is consulted only after all official teacher rounds finish.
    truth=dataset.get_channels(args.scene,args.view)>0
    witnesses=[[j for j,t in enumerate(truth) if np.array_equal(m,t)] for m in teacher['masks']]
    metadata={'scene_id':args.scene,'view_id':args.view,'window':window.tolist(),
        'dataset_root':str(dataset.root),'physical_source_count_K':len(scene['drivers']),
        'effective_layer_count_R':len(rounds),'status':teacher['status'],
        'reconstruction_max_error':maximum_error,'final_residual_max':float(abs(residual).max()),
        'rounds':rounds,'exact_true_source_witnesses_evaluation_only':witnesses,
        'candidate_renders':0,'inference_uses_true_sources':False,'response_color_scale':[0.,float(y.max())],
        'response_colormap':'magma','binary_mask':'black0/white1; blue-gray invalid obstacle',
        'orientation':'array[y,x], x right, y down; no smoothing',
        'selection':'Illustrative outcome-inspected example: among installed first10k frozen validation K4/R4,size128 windows, prefer nontrivial mask areas and low pairwise mask IoU. Not representative performance evidence.',
        'code_sha256':{str(p.relative_to(PROJECT.parent)):sha256_file(p) for p in [
            PROJECT.parent/'Phase2_Multi_Source/research/implicit_slots/mask_only_data.py',
            PROJECT.parent/'Phase2_Multi_Source/research/layered_residual/layered_residual.py',
            PROJECT.parent/'Phase2_Multi_Source/src/rind_phase2/regions.py']}}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    font_path='/System/Library/Fonts/Supplemental/Arial.ttf'
    try:font=ImageFont.truetype(font_path,22);small=ImageFont.truetype(font_path,18)
    except OSError:font=small=ImageFont.load_default()
    side=400;row_height=450;header=95
    sheet=Image.new('RGB',(4*side,header+len(rounds)*row_height),'white');draw=ImageDraw.Draw(sheet)
    draw.text((12,8),f'Teacher residual peeling | scene {args.scene}, view {args.view} | K={len(truth)}, R={len(rounds)}',font=font,fill='black')
    draw.text((12,38),f'All intensity panels share [0, {float(y.max()):.6f}]; mask is binary; x right, y down.',font=small,fill='black')
    for c,label in enumerate(['Residual before','Unit layer (0 / 1)','Removed contribution','Residual after']):draw.text((c*side+10,68),label,font=small,fill='black')
    for row,detail in enumerate(rounds):
        i=row+1;top=header+row*row_height
        for c,name in enumerate(['before','mask','removed','after']):
            with Image.open(out/f'layer_{i:02d}_{name}.png') as im:
                sheet.paste(im.convert('RGB').resize((side-8,side-8),Image.Resampling.NEAREST),(c*side+4,top))
        draw.text((12,top+side),f'Layer {i}: strength = {detail["strength"]:.9f}',font=font,fill='black')
    sheet.save(out/'teacher_peeling_overview.png',dpi=(300,300))
    (out/'README.zh-CN.md').write_text(f'''# 教师残差剥离样例

真实场景{args.scene}、视窗{args.view}，窗口{window.tolist()}。
物理源K={len(truth)}，算法有效层R={len(rounds)}，重建最大误差{maximum_error:.3g}。

overview每行一轮：剥离前残差 → 当前0/1层掩码 → 实际减去的贡献（强度×掩码）→ 剥离后残差。所有强度图使用相同色阶；掩码白1黑0；蓝灰色为障碍物。逐层图片和NPZ保持原始数据，无平滑。

先运行当前local_decomposition，再按其最终掩码重放每轮，并与同一BFS入口逐轮核对。没有运行学生，也没有生成位置概率或修改算法。真源仅在结束后核验；仅供说明，不代表总体恢复率。

复现：`.venv/bin/python scripts/export_teacher_peeling_example.py --scene {args.scene} --view {args.view}`。
''')
    print(json.dumps({'output':str(out),'K':len(truth),'R':len(rounds),'strengths':teacher['intensities'].tolist(),'max_error':maximum_error},indent=2))


if __name__=='__main__':main()
