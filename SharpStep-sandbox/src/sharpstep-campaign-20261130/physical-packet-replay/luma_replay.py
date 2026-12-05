from replay import run
if __name__=='__main__':
    for i,j in enumerate((750,2350,3950,5550,7150,8750)):
        for k,m in enumerate(('actualLuma','replay50Luma')):
            run('go',m,j,40+2*i+k)
    for i,j in enumerate((1550,3150,4750,6350,7950,9550)):
        modes=('actualBGRnew','actualLumaNew') if i%2==0 else ('actualLumaNew','actualBGRnew')
        for k,m in enumerate(modes):
            run('go',m,j,52+2*i+k)
