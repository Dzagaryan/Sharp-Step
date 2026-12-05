"""Extracted from the project and archived published implementation by build_sources.py."""
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace
WIDTH=192
FOCAL_PX=138.
def computeBlurfield(R,K,nexp,height,width):

    Kinv = np.linalg.inv(K)
    
    xi, yi = np.meshgrid(range(width),range(height))
    xi = xi.astype(np.float64)
    yi = yi.astype(np.float64)
    
    Bx = np.zeros((height,width),dtype=np.float64)
    By = np.zeros((height,width),dtype=np.float64)
    
    for row in range(height):
    
        x = xi[row,:]
        y = yi[row,:]
        z = np.ones(width, dtype=np.float64)
        X = np.vstack((x,y,z))
        
        R1 = R[:,:,row]
        R2 = R[:,:,row+nexp]
        H = K.dot(R2).dot(R1.T).dot(Kinv)
        Xp = H.dot(X)

        Xp[0,:] = Xp[0,:]/Xp[2,:]
        Xp[1,:] = Xp[1,:]/Xp[2,:]

        Bx[row,:] = np.around(Xp[0,:]-X[0,:])
        By[row,:] = np.around(Xp[1,:]-X[1,:])
        
    # Make sure that y-component is negative
    ypos = By > 0
    Bx[ypos] = -1*Bx[ypos]
    By[ypos] = -1*By[ypos]
    
    # Bx and By are saved as grayscale images. Cannot
    # have negative values so the value 128 is added.
    Bx = (Bx + 128).astype(np.uint8)
    By = (By + 128).astype(np.uint8)
    
    return Bx, By


def computeRotations(gyr, t):

    N = gyr.shape[0]
    
    # Integrate gyroscope readings
    qts = np.zeros((N-1,4),dtype=float)
    q = np.array([1,0,0,0], dtype=float)
    dq_dt = np.zeros_like(q)
    
    for k in range(0,N-1):
    
        dt = t[k+1] - t[k]
        
        dq_dt[0] = -0.5*(q[1]*gyr[k,0]+q[2]*gyr[k,1]+q[3]*gyr[k,2])
        dq_dt[1] = 0.5*(q[0]*gyr[k,0]-q[3]*gyr[k,1]+q[2]*gyr[k,2])
        dq_dt[2] = 0.5*(q[3]*gyr[k,0]+q[0]*gyr[k,1]-q[1]*gyr[k,2])
        dq_dt[3] = -0.5*(q[2]*gyr[k,0]-q[1]*gyr[k,1]-q[0]*gyr[k,2])
        
        q = q + dq_dt*dt
        q = q / np.linalg.norm(q)
        qts[k,:] = q
        
    qts = qts.T

    # Quarternions to rotation matrices
    R = np.zeros((3,3,N-1), dtype=float)
    
    for k in range(0,N-1):
        R[0,0,k] = qts[0,k]**2 + qts[1,k]**2-qts[2,k]**2-qts[3,k]**2;
        R[0,1,k] = 2 * (qts[1,k] * qts[2,k] - qts[0,k] * qts[3,k]);
        R[0,2,k] = 2 * (qts[1,k] * qts[3,k] + qts[0,k] * qts[2,k]);
        R[1,0,k] = 2 * (qts[1,k] * qts[2,k] + qts[0,k] * qts[3,k]);
        R[1,1,k] = qts[0,k]**2 - qts[1,k]**2 + qts[2,k]**2 - qts[3,k]**2;
        R[1,2,k] = 2 * (qts[2,k] * qts[3,k] - qts[0,k] * qts[1,k]);
        R[2,0,k] = 2 * (qts[1,k] * qts[3,k] - qts[0,k] * qts[2,k]);
        R[2,1,k] = 2 * (qts[2,k] * qts[3,k] + qts[0,k] * qts[1,k]);
        R[2,2,k] = qts[0,k]**2 - qts[1,k]**2 - qts[2,k]**2 + qts[3,k]**2;
    
    return R

def gyro_helpers():
    return SimpleNamespace(computeRotations=computeRotations,computeBlurfield=computeBlurfield)

def camera_matrix(height, width):
    focal = FOCAL_PX * width / WIDTH
    return np.array([[focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.]])


def imu_at(data, case, ready, times, components):
    measured = data[f"{case}_measured"]
    received = np.searchsorted(data[f"{case}_delivered"], ready + 1e-10, side="right")
    if received < 2:
        raise ValueError("Insufficient arrived IMU samples")
    values = data[f"{case}_imu"][:received, :components]
    return np.stack([np.interp(times, measured[:received], x) for x in values.T], axis=-1)


def gyro_maps(data, case, variant, extent, size):
    height, width = size
    exposure, readout = extent
    intrinsics = camera_matrix(height, width)
    helper = gyro_helpers()
    step = readout / (height - 1) if readout else exposure / height
    intervals = round(exposure / step)
    input_time = np.arange(intervals + (height if readout else 1) + 1) * step
    result = []
    for center, ready in zip(data["reference_s"], data[f"{variant}_ready"], strict=True):
        query = center - (exposure + readout) / 2 + input_time
        gyro = imu_at(data, case, ready, query, 3)
        rotation = helper.computeRotations(gyro, query)
        if readout == 0:
            end = rotation[:, :, intervals - 1]
            first = np.repeat(np.eye(3)[:, :, None], height, axis=2)
            second = np.repeat(end[:, :, None], height, axis=2)
            rotation = np.concatenate((first, second), axis=2)
        maps = helper.computeBlurfield(rotation, intrinsics, intervals, height, width)
        result.append(np.stack(maps))
    return np.stack(result)


class DeepGyro(nn.Module):
    """PyTorch inference for the published Keras U-Net and HDF5 weights."""

    def __init__(self, file):
        super().__init__()
        with h5py.File(file) as archive:
            weights = archive["model_weights"]
            layers = [weights[name] for name in weights.attrs["layer_names"] if len(weights[name].attrs["weight_names"])]
            self.layers = nn.ModuleList()
            for layer in layers:
                kernel, bias = (layer[name][:] for name in layer.attrs["weight_names"])
                height, width, a, b = kernel.shape
                if "transpose" in layer.name:
                    conv = nn.ConvTranspose2d(b, a, (height, width), stride=2)
                else:
                    conv = nn.Conv2d(a, b, (height, width), padding=(height // 2, width // 2))
                conv.weight.data.copy_(torch.from_numpy(kernel.transpose(3, 2, 0, 1).copy()))
                conv.bias.data.copy_(torch.from_numpy(bias))
                self.layers.append(conv)
        if len(self.layers) != 23:
            raise ValueError(f"Unexpected number of layers in {file}")

    def forward(self, x):
        skip = []
        for start in range(0, 10, 2):
            x = self.layers[start + 1](self.layers[start](x).relu()).relu()
            if start < 8:
                skip.append(x)
                x = F.max_pool2d(x, 2)
        for start, encoder in zip(range(10, 22, 3), reversed(skip), strict=True):
            x = self.layers[start](x)
            height, width = encoder.shape[-2:]
            x = F.pad(x, (0, width - x.shape[-1], 0, height - x.shape[-2]))
            x = torch.cat((x, encoder), dim=1)
            x = self.layers[start + 2](self.layers[start + 1](x).relu()).relu()
        return self.layers[-1](x)

