"""Release the two pre-open heads trained by the registered preload experiment."""
import numpy as np
from preload import HERE, train_archive

if __name__ == '__main__':
    models=train_archive(-.010)
    for archived, name in [('sensors','S_joint'),('all','C_joint')]:
        np.savez_compressed(HERE/f'model-preopen-{name}.npz',**models[archived])
