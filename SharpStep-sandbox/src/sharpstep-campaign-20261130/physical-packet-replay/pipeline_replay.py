from replay import run
if __name__=='__main__':
    for i,j in enumerate((1150,2750,4350,5950,7550,9150)):
        modes=('actualQueue','actualLumaNew2') if i%2==0 else ('actualLumaNew2','actualQueue')
        for k,m in enumerate((*modes,'replay50Queue')):
            run('go',m,j,64+3*i+k)
