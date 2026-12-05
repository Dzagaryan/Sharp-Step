from physical_io import *
def main():
    release=read(PROJECT/'octosense_replay_protocol.json')
    sums={}
    for ride,key in [('short','calibration'),('long','holdout')]:
        sums[ride]={}
        for side in ('left','right'):
            src=CACHE/ride/f'img_{side}.mp4'
            with src.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            assert actual==release[key][f'img_{side}_sha256']
            sums[ride][side]=actual
        prov=read(CACHE/(key+'-channels')/'provenance.json')
        with (CACHE/(key+'-channels')/'channels.npz').open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        assert sha==prov['channels_sha256'] and prov['released_data_sha256']==release[key]['data_h5_sha256']
        sums[ride]['channels']=sha
    d,r=info('short');dd,rr=info('long')
    for n in ('K','fB','axes','cam_T_lidar'):np.testing.assert_array_equal(r[n],rr[n])
    assert abs(r['fB']/r['K'][0,0]-.38370074602302817)<1e-10
    write(P/'source-check.json',dict(archives=sums,release=release['revision'],checked_shared_K_and_baseline=True,short_lidar_mount_used_as_same_rig=True))
if __name__=='__main__':main()
