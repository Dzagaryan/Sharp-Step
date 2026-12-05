from replay import run
if __name__=='__main__':
    for i,j in enumerate((2050,5250,10050)):
        modes=('actualROI','actualAreaLong') if i%2==0 else ('actualAreaLong','actualROI')
        for k,m in enumerate((*modes,'replay50ROI')):
            run('go',m,j,82+3*i+k)
