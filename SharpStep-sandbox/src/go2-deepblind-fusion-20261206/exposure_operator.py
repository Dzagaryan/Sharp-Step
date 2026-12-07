"""Planar, spatially varying shutter integration with matched bilinear adjoint.

The supplied homographies map a reference pixel at mid-exposure into each
shutter slice. To generate a blurred pixel, gather the central sharp image
with the inverse homography. Pixel coordinates include the crop origin.
"""
import torch

class ExposureOperator:
    def __init__(self,maps,origin,height,width,inverse_sampling=True):
        self.b,self.n=maps.shape[:2]
        self.h,self.w=height,width
        self.in_h,self.in_w=height,width
        dtype=maps.dtype;dev=maps.device
        y,x=torch.meshgrid(torch.arange(height,device=dev,dtype=dtype),torch.arange(width,device=dev,dtype=dtype),indexing="ij")
        pix=torch.stack((x,y),0)[None]+origin[:,:,None,None]
        pix=torch.cat((pix,torch.ones_like(pix[:,:1])),1).flatten(2)
        h=torch.linalg.inv(maps) if inverse_sampling else maps
        a=h@pix[:,None]
        grid=a[:,:,:2]/a[:,:,2:].clamp_min(.01)-origin[:,None,:,None]
        self._weights(grid,height,width)

    @classmethod
    def from_grid(cls,grid,height,width,source_shape=None):
        instance=cls.__new__(cls)
        instance.b,instance.n=grid.shape[:2]
        instance.h,instance.w=height,width
        instance.in_h,instance.in_w=source_shape or (height,width)
        instance._weights(grid,instance.in_h,instance.in_w)
        return instance

    def _weights(self,grid,height,width):
        dev=grid.device;dtype=grid.dtype
        xx=grid[:,:,0].clamp(0,width-1);yy=grid[:,:,1].clamp(0,height-1)
        lx=xx.floor().long();ly=yy.floor().long()
        fx=xx-lx;fy=yy-ly
        hi_x=(lx+1).clamp_max(width-1);hi_y=(ly+1).clamp_max(height-1)
        weights=torch.ones(self.n,device=dev,dtype=dtype)
        weights[[0,-1]]=.5
        weights/=weights.sum()
        self.taps=[]
        for cx,cy,weight in ((lx,ly,(1-fx)*(1-fy)),(hi_x,ly,fx*(1-fy)),(lx,hi_y,(1-fx)*fy),(hi_x,hi_y,fx*fy)):
            self.taps.append(((cy*width+cx).reshape(self.b,1,-1),(weight*weights[None,:,None]).reshape(self.b,1,-1)))

    def apply(self,image):
        b,c,h,w=image.shape
        if (b,h,w)!=(self.b,self.in_h,self.in_w):raise ValueError("Unexpected source geometry")
        n=self.h*self.w
        rows=image.flatten(2);out=image.new_zeros(b,c,n)
        for indices,weight in self.taps:
            value=rows.gather(2,indices.expand(-1,c,-1))*weight
            out=out+value.reshape(b,c,self.n,n).sum(2)
        return out.reshape(b,c,self.h,self.w)

    def adjoint(self,image):
        b,c,h,w=image.shape
        if (b,h,w)!=(self.b,self.h,self.w):raise ValueError("Unexpected observation geometry")
        rep=image.flatten(2)[:,:,None].expand(-1,-1,self.n,-1).reshape(b,c,-1)
        out=image.new_zeros(b,c,self.in_h*self.in_w)
        for indices,weight in self.taps:
            out.scatter_add_(2,indices.expand(-1,c,-1),rep*weight)
        return out.reshape(b,c,self.in_h,self.in_w)

def deconvolve(operator,blur,prior,regularizer,steps=4):
    # Minimize ||A x - blur||² + lambda ||x - prior||² by conjugate gradients.
    x=prior
    residual=operator.adjoint(blur-operator.apply(prior))
    direction=residual
    power=residual.square().sum((1,2,3),keepdim=True)
    for _ in range(steps):
        normal=operator.adjoint(operator.apply(direction))+regularizer*direction
        denom=(direction*normal).sum((1,2,3),keepdim=True).clamp_min(1e-14)
        alpha=power/denom
        x=x+alpha*direction
        residual=residual-alpha*normal
        next_power=residual.square().sum((1,2,3),keepdim=True)
        direction=residual+next_power/power.clamp_min(1e-14)*direction
        power=next_power
    return x

def verify():
    torch.manual_seed(126206);b,c,h,w=2,3,36,49
    for device in ("cpu","cuda"):
        x=torch.randn(b,c,h,w,device=device,dtype=torch.float64)
        y=torch.randn_like(x);mat=torch.eye(3,device=device,dtype=x.dtype).repeat(b,9,1,1)
        mat[:,:,0,2]=torch.linspace(-2,3,9,device=device);mat[:,:,1,0]=.015
        offset=x.new_tensor([[0,0],[44,87]])
        op=ExposureOperator(mat,offset,h,w)
        lhs=(op.apply(x)*y).sum();rhs=(x*op.adjoint(y)).sum()
        torch.testing.assert_close(lhs,rhs,rtol=1e-10,atol=1e-9)
        ident=ExposureOperator(torch.eye(3,device=device,dtype=x.dtype).repeat(b,9,1,1),offset,h,w)
        torch.testing.assert_close(ident.apply(x),x,rtol=0,atol=1e-12)
        torch.testing.assert_close(ident.adjoint(x),x,rtol=0,atol=1e-12)
        target=op.apply(x)
        before=(op.apply(y)-target).square().mean()
        after=(op.apply(deconvolve(op,target,y,.15))-target).square().mean()
        assert after<before
        print(device,"adjoint error",float((lhs-rhs).abs()),"data loss",float(before),float(after))
if __name__=="__main__":verify()
