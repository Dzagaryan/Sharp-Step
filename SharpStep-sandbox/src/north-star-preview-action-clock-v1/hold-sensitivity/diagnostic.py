from pathlib import Path
import sys,json,os,traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import pilot

pilot.ROOT=HERE
pilot.D['positive_lateral_m_s']=1.
pilot.D['extra_native_ticks']['positive']=14
if __name__=='__main__':
    if sys.argv[1:] == ['--score']:
        import score_clock
        score_clock.ROOT=HERE
        pilot.scene_v2.install_renderer()
        result=score_clock.run('fork-03-hold')
        (HERE/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        assert sys.argv[1:]==['--source','fork-03-hold','--dose','positive']
        try:pilot.main()
        except BaseException:
            traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
