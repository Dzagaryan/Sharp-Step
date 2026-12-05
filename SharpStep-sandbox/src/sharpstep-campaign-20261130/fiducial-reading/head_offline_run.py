"""Fresh OpenCV/PyTorch worker processes after validating an actual network invocation."""
import multiprocessing,os
if __name__=='__main__':
 multiprocessing.set_start_method('spawn');os.sched_setaffinity(0,{26,27,28})
 import cv2,torch,pre_head
 cv2.setNumThreads(1);torch.set_num_threads(1);pre_head.offline()
