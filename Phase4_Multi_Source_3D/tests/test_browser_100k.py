"""Viewer-only fixtures; never presented as the 256 production scenes."""
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import zstandard

VIEWER = Path(__file__).resolve().parents[1] / "tools/browser_100k.py"
spec = importlib.util.spec_from_file_location("browser_100k", VIEWER)
browser = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = browser
spec.loader.exec_module(browser)


def make_root(root):
    root = Path(root)
    directory = root / "scenes/0000"
    directory.mkdir(parents=True)
    L = 4
    solid = np.zeros((L,) * 3, bool); solid[0, 0, 0] = True
    a = np.zeros_like(solid); a[:, :, 2:] = True
    b = np.zeros_like(solid); b[2:, :, :] = True
    compressor = zstandard.ZstdCompressor()
    blob, index = bytearray(), []
    for j, volume in [(-1, solid), (0, a), (1, b)]:
        bits = compressor.compress(np.packbits(volume.ravel()).tobytes())
        index.append([0, j, len(blob), len(bits)]); blob.extend(bits)
    names = [("window", "i4"), ("x", "i4"), ("y", "i4"), ("z", "i4"), ("L", "i4"),
             ("Lp", "i4"), ("m", "i1"), ("mask", "u1"), ("k", "i1"), ("stream", "i1")]
    windows = np.array([(0, 100, 200, 300, L, 64, 2, 3, 2, 0)], dtype=names)
    P = np.array([[[1, 0, 0, -.6], [-1, 0, 0, .4], [0, 1, 0, -.6],
                   [0, -1, 0, .4], [0, 0, 1, -.6], [0, 0, -1, .4]]])
    meta = dict(scene_id="viewer-test-fixture", resolution=1024, k=2, family="TEST FIXTURE")
    np.savez_compressed(directory / "000000.npz", meta=np.frombuffer(json.dumps(meta).encode(), np.uint8),
                        windows=windows, obs_index=np.array(index, np.int64), obs=np.frombuffer(blob, np.uint8),
                        P=P, K=np.array([6]), geometry=np.zeros(0, np.uint8),
                        sources_hex=np.array([[float(x).hex() for x in row] for row in [[.1, .4, .7], [.9, .2, .8]]]))
    (root / "manifest").mkdir()
    row = dict(slot=0, status="accepted", scene_id=meta["scene_id"], k=2, family=meta["family"], windows=[[L, 3, 2]])
    (root / "manifest/physical.jsonl").write_text(json.dumps(row) + "\n")
    labeldir = root / "labels/scenes/0000"
    labeldir.mkdir(parents=True)
    key = "000000:00:0"
    labelmeta = [dict(key=key, status="certified_stat", tv_bound=.05, engine="fastlabel", wall=2.5)]
    np.savez_compressed(labeldir / "000000.labels.npz", cell=np.array([(1*128+2)*128+3, (4*128+5)*128+6]),
                        lo=np.array([3., 1.]), hi=np.array([3., 1.]), offsets=np.array([0, 2]),
                        metas=np.frombuffer(json.dumps(labelmeta).encode(), np.uint8),
                        status=np.frombuffer(json.dumps({key:"certified_stat", "000000:00:1":"timeout"}).encode(), np.uint8))
    return root


@pytest.fixture
def store(tmp_path):
    return browser.Store(make_root(tmp_path / "root"))


def test_manifest_and_world_coordinate_scene(store):
    assert len(store.catalog()["scenes"]) == 1
    scene = store.scene_info(0)
    assert scene["sources"][0] == pytest.approx([102.4, 409.6, 716.8])
    assert scene["windows"][0]["origin"] == [100, 200, 300]
    vertices = np.array(scene["obstacles"][0]["vertices"])
    assert vertices.min(axis=0) == pytest.approx([409.6]*3)
    assert vertices.max(axis=0) == pytest.approx([614.4]*3)
    assert scene["warnings"] == []


def test_slice_zyx_layout():
    volume = np.arange(24).reshape(2,3,4)
    np.testing.assert_equal(browser.plane_zyx(volume,"xy",1), volume[1,:,:])
    np.testing.assert_equal(browser.plane_zyx(volume,"xz",2), volume[:,2,:])
    np.testing.assert_equal(browser.plane_zyx(volume,"yz",3), volume[:,:,3])


def test_slices_and_source_count_sum(store):
    plane = store.slice(0,0,0,"xy",2)
    assert plane["values"][1] == [0,0,1,1]
    assert plane["fixed_coordinate"] == 302.5
    assert plane["origin"] == [100,200]
    assert store.slice(0,0,1,"xz",1)["values"][2] == [1]*4
    assert store.slice(0,0,-1,"xy",2)["values"][1] == [1,1,2,2]
    assert store.slice(0,0,-1,"xy",0)["values"][0][0] == -1


def test_posterior_projections_are_mass_preserving_and_xyz(store):
    label = store.posterior(0,0,0)
    assert label["certified"] and label["status"] == "certified_stat"
    assert label["q"] == pytest.approx([.75,.25])
    for plane in label["projections"].values():
        assert np.sum(plane) == pytest.approx(1)
    assert label["projections"]["xy"][2][1] == .75
    assert label["projections"]["xz"][3][1] == .75
    assert label["projections"]["yz"][3][2] == .75
    assert label["points"][0] == pytest.approx([12,20,28])


def test_missing_labels_are_never_true_source_fallback(store):
    assert store.posterior(0,0,1)["status"] == "timeout"
    (store.root / "labels/scenes/0000/000000.labels.npz").unlink()
    missing = store.posterior(0,0,0)
    assert missing["status"] == "unavailable" and "q" not in missing


def test_display_point_cap_does_not_change_projection_mass():
    label = browser.posterior_display(np.arange(10), np.ones(10), 1024, max_points=2)
    assert len(label["points"]) == 2
    assert label["displayed_mass"] == pytest.approx(.2)
    assert np.sum(label["projections"]["xy"]) == pytest.approx(1)


@pytest.mark.parametrize("cells,lo", [([-1],[1]),([128**3],[1]),([1],[-1]),([1],[0]),([1],[np.nan]),([1,1],[1,1])])
def test_invalid_probability_data_rejected(cells,lo):
    with pytest.raises(ValueError):
        browser.posterior_display(cells,lo,1024)


@pytest.mark.parametrize("query", [(0,0,0,"xy",4),(0,0,2,"xy",0),(0,1,0,"xy",0),(0,0,0,"bad",0)])
def test_invalid_slice_queries_rejected(store, query):
    with pytest.raises((ValueError,KeyError)):
        store.slice(*query)


def test_volume_uses_stored_zyx_and_masks_solid(store):
    volume=store.volume(0,0,0)
    assert volume['origin']==[100,200,300] and volume['L']==4
    assert volume['edges']['x']==[100,101,102,103,104]
    assert volume['edges']['z']==[300,301,302,303,304]
    assert volume['counts']==dict(voxels=64,solid=1,free=63,lit=32,dark=31)
    means=np.array(volume['mean_response']).reshape(4,4,4)
    assert means[0,1].tolist()==[0,0,1,1]
    assert volume['solid_fraction'][0]==1
    assert volume is store.volume(0,0,0)
    summed=store.volume(0,0,-1)
    assert np.array(summed['mean_response']).reshape(4,4,4)[2,1].tolist()==[1,1,2,2]
    assert summed['vmax']==2 and store.volume(0,0,1)['mean_response']!=volume['mean_response']


def test_coarse_volume_preserves_counts_and_response_and_last_block():
    z,y,x=np.indices((17,18,19))
    solid=x%7==0
    response=((x+y+z)%4).astype(np.uint8)
    volume=browser.response_volume(solid,response,[100,200,300],max_side=8)
    assert volume['step']==3 and volume['grid_shape_zyx']==[6,6,7]
    assert volume['edges']['x'][-2:]==[118,119]
    assert volume['edges']['z'][-2:]==[315,317]
    dx,dy,dz=[np.diff(volume['edges'][axis]) for axis in 'xyz']
    counts=dz[:,None,None]*dy[None,:,None]*dx[None,None,:]
    free=counts*(1-np.array(volume['solid_fraction']).reshape(counts.shape))
    mean=np.array(volume['mean_response']).reshape(counts.shape)
    lit=np.array(volume['lit_fraction']).reshape(counts.shape)
    assert np.sum(mean*free)==pytest.approx(response[~solid].sum())
    assert np.sum(lit*free)==pytest.approx(np.count_nonzero((response>0)&~solid))
    assert volume['counts']['solid']==np.count_nonzero(solid)
    assert volume['counts']['dark']==np.count_nonzero((response==0)&~solid)


@pytest.mark.parametrize('mass,limit',[(0,1),(1.1,1),(.9,0),(.9,100001),(float('nan'),10)])
def test_probability_display_settings_validated(mass,limit):
    with pytest.raises(ValueError):browser.posterior_display([1],[1],1024,mass=mass,max_points=limit)


def test_3d_api_real_payload_and_invalid_queries(store):
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import urlopen
    from urllib.error import HTTPError
    server=ThreadingHTTPServer(('127.0.0.1',0),browser.make_handler(store))
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    base='http://127.0.0.1:'+str(server.server_port)
    try:
        with urlopen(base+'/api/volume?slot=0&window=0&source=0&max_side=32') as response:
            assert json.load(response)['counts']['lit']==32
        with urlopen(base+'/api/posterior?slot=0&window=0&source=0&mass=0.5&max_points=1') as response:
            data=json.load(response);assert data['displayed_mass']==.75
            assert np.sum(data['projections']['xy'])==1
        with pytest.raises(HTTPError) as error:
            urlopen(base+'/api/volume?slot=0&window=0&source=0&max_side=1000')
        assert error.value.code==400
        with urlopen(base+'/api/volume?slot=0&window=0&source=-1&strengths=0.23,0.61') as response:
            weighted=json.load(response);assert max(weighted['mean_response'])==pytest.approx(.84)
            assert weighted['weighted'] is True
        with urlopen(base+'/api/components?slot=0&window=0&index=2&strengths=0.23,0.61') as response:
            data=json.load(response);assert data['total'][1]==pytest.approx([.61,.61,.84,.84])
        with pytest.raises(HTTPError) as error:
            urlopen(base+'/api/slice?slot=0&window=0&source=0&axis=xy&index=0&strengths=0,1')
        assert error.value.code==400
    finally:
        server.shutdown();server.server_close();worker.join()


def test_weighted_components_sum_and_probability_is_unchanged(store):
    weights=[.23,.61]
    before=store.posterior(0,0,0)
    components=store.components(0,0,2,strengths=weights)
    parts=[np.array(row['values']) for row in components['components']]
    np.testing.assert_allclose(sum(parts),components['total'])
    full=store.slice(0,0,-1,'xy',2,strengths=weights)
    np.testing.assert_allclose(full['values'],components['total'])
    assert full['vmax']==pytest.approx(.84) and not full['binary_channel']
    single=store.slice(0,0,0,'xy',2,strengths=weights)
    assert single['values'][1]==pytest.approx([0,0,.23,.23])
    assert single['vmax']==.23 and single['binary_channel']
    blocked=store.components(0,0,0,strengths=weights)
    assert blocked['total'][0][0]==-1 and all(row['values'][0][0]==-1 for row in blocked['components'])
    volume=store.volume(0,0,-1,strengths=weights)
    means=np.array(volume['mean_response']).reshape(4,4,4)
    assert means[2,1].tolist()==pytest.approx([.61,.61,.84,.84])
    assert store.posterior(0,0,0)==before
    # Changing viewer amplitudes must invalidate response caches, not reuse old values.
    other=store.volume(0,0,-1,strengths=[.1,.2])
    assert max(other['mean_response'])==pytest.approx(.3)
    assert max(store.volume(0,0,-1)['mean_response'])==2


def test_fractional_volume_is_not_truncated_during_aggregation():
    solid=np.zeros((17,17,17),bool);response=np.full(solid.shape,.12345)
    data=browser.response_volume(solid,response,[0,0,0],max_side=8)
    np.testing.assert_allclose(data['mean_response'],.12345)


@pytest.mark.parametrize('values',[[.3],[.3,.7,.8],[0,.3],[1,.3],[-.1,.3],[float('nan'),.3],[float('inf'),.3]])
def test_invalid_viewer_strengths_rejected(store,values):
    with pytest.raises(ValueError):store.volume(0,0,-1,strengths=values)


def test_browser_strength_state_is_deterministic_persisted_and_scene_specific():
    import base64,shutil,subprocess
    node=shutil.which('node')
    if not node:pytest.skip('Node unavailable for browser-settings check')
    source=(VIEWER.parent/'web_100k/response_settings.js').read_bytes()
    module='data:text/javascript;base64,'+base64.b64encode(source).decode()
    code='''import assert from 'node:assert/strict';
const m=await import(MODULE);
const memory=new Map();const storage={getItem:k=>memory.get(k)||null,setItem:(k,v)=>memory.set(k,v)};
const a=m.readStrengths(storage,'root','sceneA',4,7);
assert(m.validStrengths(a,4));assert.deepEqual(a,m.demoStrengths('sceneA',4,7));
m.saveStrengths(storage,'root','sceneA',[.1,.2,.3,.4]);
assert.deepEqual(m.readStrengths(storage,'root','sceneA',4,999),[.1,.2,.3,.4]);
assert.notDeepEqual(m.readStrengths(storage,'root','sceneB',4,7),[.1,.2,.3,.4]);
assert.notDeepEqual(m.readStrengths(storage,'otherRoot','sceneA',4,7),[.1,.2,.3,.4]);
assert.throws(()=>m.saveStrengths(storage,'root','sceneA',[0,.2,.3,.4]));
console.log('browser settings PASS');
'''.replace('MODULE',json.dumps(module))
    result=subprocess.run([node,'--input-type=module','-e',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
