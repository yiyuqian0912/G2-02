#!/usr/bin/env python3
"""Create native editable draw.io/SVG and vector PDF method figures.

The scene graph is shared by every renderer. No training/cache files are edited.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import textwrap
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/pdf/rind_training'
W = 1520
PT_SCALE = 486 / W  # 6.75 inch ICML text width
C = {'ink': '#202A35', 'teacher': '#245F91', 'student': '#23715E',
     'loss': '#8A6223', 'gate': '#655582', 'frame': '#67717B'}


class Diagram:
    def __init__(self, name, filename, height):
        self.name, self.filename, self.height = name, filename, height
        self.nodes, self.texts, self.edges, self.frames = [], [], [], []

    def text(self, x, y, value, size=27, bold=False, color='ink', anchor='start'):
        self.texts.append(dict(x=x, y=y, value=value, size=size, bold=bold,
                               color=C.get(color, color), anchor=anchor))

    def box(self, key, x, y, width, height, title, lines=(), color='ink', title_size=26, body_size=26):
        self.nodes.append(dict(key=key, x=x, y=y, w=width, h=height, title=title,
                               lines=list(lines), color=C.get(color, color),
                               title_size=title_size, body_size=body_size))
        return key

    def edge(self, key, points, color='ink', dashed=False, arrow=True):
        self.edges.append(dict(key=key, points=points, color=C.get(color, color),
                              dashed=dashed, arrow=arrow))

    def frame(self, x, y, width, height, color='frame', dashed=False):
        self.frames.append(dict(x=x, y=y, w=width, h=height,
                                color=C.get(color, color), dashed=dashed))


def decomposition_detail():
    d = Diagram('A. Method overview', 'rind_phase2_method', 1150)
    d.text(24, 33, '(a) Offline answer construction', 31, True, 'teacher')
    d.box('teacher_input', 24, 83, 270, 137, 'RIND training data',
          ['Response y', 'Scene geometry S', 'Obstacle mask'], 'teacher', body_size=25.5)
    d.box('teacher', 355, 83, 400, 137, 'BFS residual teacher',
          ['Skip all-lit / all-dark windows', 'Minimum-positive + BFS → peel'], 'teacher', body_size=25.5)
    d.box('teacher_count', 870, 83, 240, 137, 'Count target R*', ['Final answer only'], 'teacher')
    d.box('teacher_masks', 1190, 83, 306, 137, 'Unordered masks', ['Target set {M*}'], 'teacher')
    d.edge('teacher_data', [(294, 151), (355, 151)], 'teacher')
    d.edge('teacher_count_target', [(755, 151), (870, 151)], 'teacher')
    d.edge('teacher_mask_target', [(803, 151), (803, 60), (1343, 60), (1343, 83)], 'teacher')

    d.text(24, 294, '(b) Student: autonomous decomposition', 31, True, 'student')
    d.text(1130, 294, '(c) Set supervision', 31, True, 'loss')
    d.box('student_input', 24, 520, 270, 140, 'Student inputs',
          ['Original response y', 'w = (x0, y0, size)'], 'student', body_size=25.5)
    d.box('encoder', 355, 520, 300, 140, 'Shared encoder',
          ['Multi-scale response', '+ boundary features'], 'student')
    d.box('count_head', 750, 350, 300, 105, 'Count prediction',
          ['Global + slot heads'], 'student')
    d.box('extractor', 750, 520, 300, 140, 'Shared extractor',
          ['Binary mask M̂(t)', 'Recurrent memory'], 'student')
    d.box('debit', 750, 710, 300, 98, 'Feasible subtraction',
          ['r ← r − â M̂'], 'student')
    d.text(337, 850, 'â: minimum residual on predicted support', 25.5, color='student')
    d.edge('student_response', [(294, 590), (355, 590)], 'student')
    d.edge('encoder_to_count', [(505, 520), (505, 402), (750, 402)], 'student')
    d.edge('encoded_response_to_extractor', [(655, 590), (750, 590)], 'student')
    d.edge('predicted_count_controls_steps', [(900, 455), (900, 520)], 'student')
    d.text(917, 493, 'R̂ steps', 25.5, color='student')
    d.edge('mask_to_debit', [(935, 660), (935, 710)], 'student')
    d.edge('residual_feedback', [(750, 760), (692, 760), (692, 690), (830, 690), (830, 660)], 'student')
    d.text(337, 742, 'Initialize r(0) = y', 27, color='student')
    d.text(337, 783, 'Student-generated residuals', 25.5, color='student')
    d.text(24, 350, 'No full-scene geometry input', 26)
    d.text(24, 394, 'No teacher forcing', 26)

    d.box('count_loss', 1130, 350, 300, 105, 'Count loss Lcount', ['Cross-entropy (CE)'], 'loss', body_size=25.5)
    d.box('matching', 1130, 520, 300, 140, 'Unordered matching',
          ['Shape-only Hungarian', 'Two unordered sets'], 'loss', body_size=25.5)
    d.box('shape_loss', 1130, 710, 300, 98, 'Shape loss Lshape', ['Normalized BCE + Dice'], 'loss', body_size=25.5)
    d.edge('predicted_count_loss', [(1050, 402), (1130, 402)])
    d.edge('predicted_mask_set', [(1050, 590), (1130, 590)])
    d.edge('mask_loss', [(1280, 660), (1280, 710)], 'loss')
    d.edge('teacher_count_supervision', [(990, 220), (990, 256), (1450, 256), (1450, 402), (1430, 402)], 'teacher', dashed=True)
    d.edge('teacher_mask_supervision', [(1343, 220), (1470, 220), (1470, 590), (1430, 590)], 'teacher', dashed=True)
    d.text(1125, 842, 'L = ½ Lcount + ½ Lshape', 27, True, 'loss')

    d.text(24, 897, '(d) Formal evaluation / deployment only: no gradients', 31, True, 'gate')
    d.box('verify_inputs', 24, 948, 350, 116, 'Proposed decomposition',
          ['Binary mask set {M̂(t)}', '+ original response y'], 'gate')
    d.box('strength_fit', 440, 948, 330, 116, 'Positive scalar fitting',
          ['Fixed predicted masks', 'No mask alteration'], 'gate')
    d.box('conservation', 835, 948, 330, 116, 'Conservation gate',
          ['Residual ≥ 0', 'Reconstruction error ≤ ε'], 'gate')
    d.box('accept', 1270, 931, 226, 59, 'Accepted', color='gate', title_size=27)
    d.box('reject', 1270, 1022, 226, 59, 'Unresolved', color='gate', title_size=27)
    d.edge('proposals_to_fit', [(374, 1006), (440, 1006)], 'gate')
    d.edge('fit_to_gate', [(770, 1006), (835, 1006)], 'gate')
    d.edge('accepted_branch', [(1165, 1006), (1215, 1006), (1215, 960), (1270, 960)], 'gate')
    d.edge('unresolved_branch', [(1215, 1006), (1215, 1051), (1270, 1051)], 'gate')
    d.edge('legend_data', [(24, 1120), (110, 1120)])
    d.text(132, 1120, 'Data / computation', 25.5)
    d.edge('legend_supervision', [(560, 1120), (646, 1120)], 'teacher', dashed=True)
    d.text(668, 1120, 'Teacher targets: loss only', 25.5)
    return d


def method():
    """Requested three-block research chain; details belong in the caption."""
    d=Diagram('RIND: teachers, student, and active observation','rind_phase2_method',1120)
    d.text(24,33,'(a) Dual-teacher supervision',31,True,'teacher')
    d.box('layer_teacher',300,85,280,150,'Residual teacher',
          ['Count + layer masks'],'teacher',body_size=25.5)
    d.box('location_teacher',650,85,300,150,'Probability teacher',
          ['Single-source fields'],'teacher',body_size=25.5)
    d.text(24,151,'Offline targets',27,color='teacher')
    d.text(1040,151,'Two learned capabilities',27,color='teacher')

    d.text(24,332,'(b) Student inference',31,True,'student')
    d.box('local_input',24,400,240,150,'Local response',
          ['y + window w'],'student',body_size=25.5)
    d.box('decomposer',300,400,280,150,'Decompose',
          ['Single-layer masks','Unit responses'],'student',body_size=25.5)
    d.box('source_locator',650,400,300,150,'Shared locator',
          ['Single-source inversion','Per-layer fields'],'student',body_size=25.5)
    d.box('layer_fusion',1020,400,200,150,'Layer fusion',
          ['Merge fields'],'student',body_size=25.5)
    d.box('window_field',1280,400,216,150,'Source field',
          ['P_window(s)'],'student',body_size=25.5)
    d.edge('supervise_decomposition',[(440,235),(440,400)],'teacher',dashed=True)
    d.edge('supervise_localization',[(800,235),(800,400)],'teacher',dashed=True)
    d.edge('input_to_layers',[(264,475),(300,475)],'student')
    d.edge('layers_to_locator',[(580,475),(650,475)],'student')
    d.edge('layer_fields_to_fusion',[(950,475),(1020,475)],'student')
    d.edge('fused_window_field',[(1220,475),(1280,475)],'student')

    d.text(24,672,'(c) RL-guided observation',31,True,'gate')
    d.box('view_fusion',1140,750,356,150,'View fusion',
          ['Across observations'],'gate',body_size=25.5)
    d.box('policy',720,750,300,150,'RL policy',
          ['Choose next window'],'gate',body_size=25.5)
    d.box('view_action',340,750,300,150,'Expand view',
          ['Budgeted observation'],'gate',body_size=25.5)
    d.box('new_response',24,750,240,150,'New response',
          ['Acquire response'],'gate',body_size=25.5)
    d.box('final_locations',1140,970,356,100,'Source localization',
          ['Refined location field'],'gate',body_size=25.5)
    d.edge('current_field_to_belief',[(1388,550),(1388,700),(1318,700),(1318,750)],'gate')
    d.edge('belief_to_policy',[(1140,825),(1020,825)],'gate')
    d.edge('policy_to_action',[(720,825),(640,825)],'gate')
    d.edge('action_to_measurement',[(340,825),(264,825)],'gate')
    d.edge('new_observation_feedback',[(24,825),(12,825),(12,475),(24,475)],'gate')
    d.edge('stop_with_localization',[(870,900),(870,1020),(1140,1020)],'gate')
    d.text(890,960,'Stop',26,color='gate')
    d.edge('overview_legend_data',[(24,1090),(110,1090)])
    d.text(132,1090,'Inference / observation flow',25.5)
    d.edge('overview_legend_supervision',[(700,1090),(786,1090)],'teacher',dashed=True)
    d.text(808,1090,'Teacher supervision',25.5)
    return d


def protocol():
    d = Diagram('B. Incremental training protocol', 'rind_r4_incremental_protocol', 890)
    d.text(24, 33, '(a) Fixed data scope', 31, True, 'teacher')
    d.box('original_cache', 24, 85, 330, 130, 'Existing RIND split',
          ['Fixed geometry split', 'Preserve original artifacts'], 'teacher', body_size=25.5)
    d.box('new_train', 430, 85, 440, 130, 'NEW unique R = 4 windows',
          ['Unchanged BFS labels; deduplicated', 'Reuse compatible prepared cache'], 'teacher', body_size=25.5)
    d.box('cohort', 1000, 85, 496, 130, 'Fixed validation / test: R = 1–4',
          ['12,145 validation; 12,139 test windows', 'R ≥ 5 is outside this experiment'], 'teacher', body_size=25.5)
    d.edge('unused_training_views', [(354, 150), (430, 150)], 'teacher')
    d.text(24, 252, 'No old training-window replay', 27, True, 'teacher')

    d.text(24, 320, '(b) Incremental fine-tuning', 31, True, 'student')
    d.box('warm_start', 24, 374, 330, 132, 'Starting checkpoint',
          ['v6 best: epoch 46', 'Inherit all learned weights'], 'student', body_size=25.5)
    d.box('fine_tune', 430, 374, 440, 132, 'Update student on NEW R4 only',
          ['L = ½ Lcount + ½ Lshape', 'LR 2e-6; ≤10 epochs; patience 3'], 'student', body_size=25.5)
    d.box('selection', 1000, 374, 496, 132, 'Validation checkpoint selection',
          ['Improve mean R4 count / shape accuracy', 'R1–R3 degradation guards: ≤0.5 pp'], 'student', body_size=25.5)
    d.edge('warm_start_weights', [(354, 440), (430, 440)], 'student')
    d.edge('new_data_into_optimization', [(650, 215), (650, 374)], 'teacher')
    d.edge('updated_weights', [(870, 440), (1000, 440)], 'student')
    d.edge('validation_into_selection', [(1248, 215), (1248, 374)], 'teacher', dashed=True)
    d.text(1000, 550, 'Keep original best if no eligible gain', 25.5, color='student')

    d.text(24, 621, '(c) Locked test comparison', 31, True, 'gate')
    d.box('checkpoint_pair', 24, 680, 410, 132, 'Baseline + selected model',
          ['Original best is never overwritten', 'Test data does not select weights'], 'gate', body_size=25.5)
    d.box('paired_eval', 520, 680, 416, 132, 'Same-view paired evaluation',
          ['Same labels / matching / IoU', 'All scoped windows count'], 'gate', body_size=25.5)
    d.box('reports', 1030, 680, 466, 132, 'Two primary metrics',
          ['Exact count accuracy; layer IoU ≥ 0.90', 'Also report conservation coverage'], 'gate', body_size=25.5)
    d.edge('pair_to_test', [(434, 746), (520, 746)], 'gate')
    d.edge('test_to_report', [(936, 746), (1030, 746)], 'gate')
    d.edge('selected_model_to_pair', [(1496, 440), (1510, 440), (1510, 588), (460, 588), (460, 650), (229, 650), (229, 680)], 'student')
    d.edge('protocol_legend_data', [(24, 863), (110, 863)])
    d.text(132, 863, 'Data / model flow', 25.5)
    d.edge('protocol_legend_eval', [(560, 863), (646, 863)], 'teacher', dashed=True)
    d.text(668, 863, 'Validation only; no gradients', 25.5)
    return d


def all_texts(d):
    result=list(d.texts)
    for n in d.nodes:
        line_height=31
        total=(len(n['lines'])+1)*line_height
        start=n['y']+n['h']/2-total/2+line_height/2
        result.append(dict(x=n['x']+n['w']/2,y=start,value=n['title'],size=n['title_size'],bold=True,
                           color=n['color'],anchor='middle',box=n['key'],max_width=n['w']-22))
        for i,line in enumerate(n['lines']):
            result.append(dict(x=n['x']+n['w']/2,y=start+(i+1)*line_height,value=line,size=n['body_size'],bold=False,
                               color=C['ink'],anchor='middle',box=n['key'],max_width=n['w']-22))
    return result


def drawio_page(d):
    page=ET.Element('diagram',id=d.filename,name=d.name)
    model=ET.SubElement(page,'mxGraphModel',dx=str(W),dy=str(d.height),grid='1',gridSize='10',guides='1',
                        tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',
                        pageWidth=str(W),pageHeight=str(d.height),math='0',shadow='0')
    root=ET.SubElement(model,'root')
    ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
    def vertex(key,x,y,w,h,value,style,parent='1'):
        cell=ET.SubElement(root,'mxCell',id=key,value=value,style=style,vertex='1',parent=parent)
        ET.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    for i,f in enumerate(d.frames):
        vertex(f'frame-{i}',f['x'],f['y'],f['w'],f['h'],'',f'fillColor=none;strokeColor={f["color"]};strokeWidth=2.2;dashed={int(f["dashed"])};')
    for n in d.nodes:
        vertex(n['key'],n['x'],n['y'],n['w'],n['h'],'','group;')
        vertex(n['key']+'-box',0,0,n['w'],n['h'],'',
               f'rounded=1;arcSize=5;fillColor=#FFFFFF;strokeColor={n["color"]};strokeWidth=2.2;',n['key'])
    for i,t in enumerate(all_texts(d)):
        # Text is a separate native object; no raster images / foreignObjects.
        width=t.get('max_width',min(W-t['x']-5,950))
        x=t['x']-width/2 if t['anchor']=='middle' else t['x']
        y=t['y']-19;parent='1'
        if t.get('box'):
            n=next(n for n in d.nodes if n['key']==t['box'])
            x-=n['x'];y-=n['y'];parent=n['key']
        align='center' if t['anchor']=='middle' else 'left'
        vertex(f'text-{i}',x,y,width,38,t['value'],
               f'text;html=0;whiteSpace=wrap;overflow=visible;align={align};verticalAlign=middle;'
               f'fontFamily=Arial;fontSize={t["size"]};fontStyle={int(t["bold"])};fontColor={t["color"]};'
               'strokeColor=none;fillColor=none;spacing=0;',parent)
    for e in d.edges:
        def anchor(point):
            x,y=point
            for n in d.nodes:
                inside=n['x']-1<=x<=n['x']+n['w']+1 and n['y']-1<=y<=n['y']+n['h']+1
                on_edge=min(abs(x-n['x']),abs(x-n['x']-n['w']),abs(y-n['y']),abs(y-n['y']-n['h']))<1
                if inside and on_edge:return n,(x-n['x'])/n['w'],(y-n['y'])/n['h']
        source,target=anchor(e['points'][0]),anchor(e['points'][-1])
        attachments={};ports=''
        if source:
            n,x,y=source;attachments['source']=n['key']
            ports+=f'exitX={x};exitY={y};exitPerimeter=0;'
        if target:
            n,x,y=target;attachments['target']=n['key']
            ports+=f'entryX={x};entryY={y};entryPerimeter=0;'
        cell=ET.SubElement(root,'mxCell',id=e['key'],value='',parent='1',edge='1',
             style=f'edgeStyle=none;rounded=0;html=0;strokeColor={e["color"]};strokeWidth=2.2;'
                   f'dashed={int(e["dashed"])};dashPattern=7 5;endArrow={"block" if e["arrow"] else "none"};endFill=1;'+ports,
             **attachments)
        geometry=ET.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'})
        first,last=e['points'][0],e['points'][-1]
        ET.SubElement(geometry,'mxPoint',x=str(first[0]),y=str(first[1]),attrib={'as':'sourcePoint'})
        ET.SubElement(geometry,'mxPoint',x=str(last[0]),y=str(last[1]),attrib={'as':'targetPoint'})
        if len(e['points'])>2:
            array=ET.SubElement(geometry,'Array',attrib={'as':'points'})
            for x,y in e['points'][1:-1]:ET.SubElement(array,'mxPoint',x=str(x),y=str(y))
    return page


def arrow_polygon(points):
    a,b=points[-2],points[-1]
    dx,dy=b[0]-a[0],b[1]-a[1]
    norm=(dx*dx+dy*dy)**.5;ux,uy=dx/norm,dy/norm
    return [(b[0],b[1]),(b[0]-12*ux+5*uy,b[1]-12*uy-5*ux),
            (b[0]-12*ux-5*uy,b[1]-12*uy+5*ux)]


def render_svg(d, page):
    single=ET.Element('mxfile',host='app.diagrams.net',type='device',version='24.7.17')
    single.append(copy.deepcopy(page))
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='6.75in',
                   height=f'{d.height*PT_SCALE/72:.6f}in',viewBox=f'0 0 {W} {d.height}',
                   content=ET.tostring(single,encoding='unicode'),role='img')
    ET.SubElement(svg,'title').text=d.name
    ET.SubElement(svg,'desc').text='Editable vector diagram with embedded native draw.io XML.'
    ET.SubElement(svg,'rect',width=str(W),height=str(d.height),fill='#FFFFFF')
    for n in d.nodes:
        ET.SubElement(svg,'rect',id=n['key'],x=str(n['x']),y=str(n['y']),width=str(n['w']),height=str(n['h']),
                      rx='6',fill='#FFFFFF',stroke=n['color'],attrib={'stroke-width':'2.2'})
    for e in d.edges:
        attrs={'id':e['key'],'points':' '.join(f'{x},{y}' for x,y in e['points']),
               'fill':'none','stroke':e['color'],'stroke-width':'2.2','stroke-linejoin':'round'}
        if e['dashed']:attrs['stroke-dasharray']='7 5'
        ET.SubElement(svg,'polyline',attrs)
        if e['arrow']:ET.SubElement(svg,'polygon',points=' '.join(f'{x},{y}' for x,y in arrow_polygon(e['points'])),fill=e['color'])
    for i,t in enumerate(all_texts(d)):
        text=ET.SubElement(svg,'text',id=f'label-{i}',x=str(t['x']),y=str(t['y']),fill=t['color'],
             attrib={'font-family':'Arial, Helvetica, sans-serif','font-size':str(t['size']),
                     'font-weight':'700' if t['bold'] else '400','text-anchor':t['anchor'],
                     'dominant-baseline':'central'})
        text.text=t['value']
    ET.indent(svg)
    ET.ElementTree(svg).write(OUT/(d.filename+'.svg'),encoding='utf-8',xml_declaration=True)


def render_mpl(d):
    plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(6.75,d.height*PT_SCALE/72),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(d.height,0);ax.axis('off')
    for n in d.nodes:
        ax.add_patch(FancyBboxPatch((n['x'],n['y']),n['w'],n['h'],boxstyle='round,pad=0,rounding_size=6',
                                  facecolor='white',edgecolor=n['color'],linewidth=2.2*PT_SCALE))
    for e in d.edges:
        x,y=zip(*e['points'])
        ax.add_line(Line2D(x,y,color=e['color'],linewidth=2.2*PT_SCALE,
                          linestyle=(0,(7*PT_SCALE,5*PT_SCALE)) if e['dashed'] else '-'))
        if e['arrow']:ax.add_patch(Polygon(arrow_polygon(e['points']),closed=True,color=e['color'],linewidth=0))
    texts=[]
    for t in all_texts(d):
        obj=ax.text(t['x'],t['y'],t['value'],fontsize=t['size']*PT_SCALE,
                    fontweight='bold' if t['bold'] else 'normal',color=t['color'],
                    ha='center' if t['anchor']=='middle' else 'left',va='center')
        texts.append((t,obj))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer();errors=[]
    for t,obj in texts:
        extent=obj.get_window_extent(renderer)
        inverse=ax.transData.inverted()
        bounds=inverse.transform(extent.get_points())
        if bounds[:,0].min()<2 or bounds[:,0].max()>W-2 or bounds[:,1].min()<2 or bounds[:,1].max()>d.height-2:
            errors.append(('canvas',t['value'],bounds.tolist()))
        if 'max_width' in t:
            width_units=extent.width/(fig.get_figwidth()*fig.dpi)*W
            if width_units>t['max_width']+1:
                errors.append((t['box'],t['value'],round(width_units,1),t['max_width']))
    if errors:raise ValueError('Node text overflows: '+str(errors))
    fig.savefig(OUT/(d.filename+'.pdf'),metadata={'Title':d.name,'Creator':'RIND editable figure builder'})
    fig.savefig(OUT/(d.filename+'.png'),dpi=400,facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    diagrams=[method()]
    mxfile=ET.Element('mxfile',host='app.diagrams.net',type='device',version='24.7.17',pages=str(len(diagrams)))
    for d in diagrams:
        page=drawio_page(d);mxfile.append(page)
        render_svg(d,page);render_mpl(d)
    ET.indent(mxfile)
    ET.ElementTree(mxfile).write(OUT/'RIND_training_flow.drawio',encoding='utf-8',xml_declaration=True)
    (OUT/'diagram_layout.json').write_text(json.dumps([d.__dict__ for d in diagrams],ensure_ascii=False,indent=2))
    print(OUT)


if __name__=='__main__':main()
