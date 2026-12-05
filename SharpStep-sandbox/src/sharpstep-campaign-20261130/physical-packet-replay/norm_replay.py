from replay import run
if __name__=='__main__':
    for i,j in enumerate((750,2350,3950,5550,7150,8750)):
        run('go','norm30causal',j,34+i)
