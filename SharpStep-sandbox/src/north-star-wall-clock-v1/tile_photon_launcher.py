"""Use one declared row-tiled stochastic camera for both serial and concurrent comparisons."""
import os
from pathlib import Path
import sys
import traceback
import photon_paced
from render import write_json
from tile_noise import TileNoise


class TilePhoton(photon_paced.LivePhoton):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);mode=os.environ['SHARPSTEP_PHOTON_TILE_MODE']
        self.tile_noise=TileNoise(self.seed,self.photon.light,mode)
        prepare=self.photon.prepare_exposures
        def register(t):
            first=len(self.photon.plan);prepare(t)
            for i in range(first,len(self.photon.plan)):self.tile_noise.prepare(i,self.photon.exposure_ms(i))
        self.photon.prepare_exposures=register
        self.photon.camera_output=lambda linear,i:self.tile_noise.acquire(linear,i,self.photon.exposure_ms(i))

    def finish(self):
        super().finish();self.tile_noise.close()
        write_json(self.output/'photon-tiles.json',dict(mode=self.tile_noise.mode,tiles=self.tile_noise.ranges,
                   mode_independent_rng='SeedSequence [289612, scene_seed, frame_index, 1000, exposure_ms, tile_index, kind] PCG64',
                   noise_per_frame=self.tile_noise.records))

if __name__=='__main__':
    try:
        photon_paced.LivePhoton=TilePhoton;photon_paced.main()
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
