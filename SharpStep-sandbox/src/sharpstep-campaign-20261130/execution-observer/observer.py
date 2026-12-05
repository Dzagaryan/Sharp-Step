import numpy as np
from scipy.special import expit
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def regression(x,y,alpha):
    fit = make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver='svd'))
    return fit.fit(x,y)


def independent_inputs(a,j,kind):
    width = 34 if kind=='sensors' else 46
    v = a['observation'][:,:,j,:,:width].copy()
    old = a['past'][:,j]
    if kind=='sensors':
        # The serialized four previous actuator summaries occupy 4*12 columns.
        old = np.column_stack((old[:,:136],old[:,-3:]))
    return old, v.reshape(len(v),2,-1), a['delta']


def features(older,obs,delta,conditional):
    n = len(older)
    x = np.concatenate((np.repeat(older[:,None,:],2,axis=1),obs),axis=-1)
    if conditional:
        d = np.repeat(delta[:,None,:],2,axis=1)
        interactions = (obs[...,None]*d[:,:,None,:]).reshape(n,2,-1)
        x = np.concatenate((x,d,interactions),axis=-1)
    return x.reshape(2*n,-1)


def classifier_features(obs,delta):
    d = delta[:,None,None,:]
    return np.concatenate((obs,(obs[...,None]*d).reshape(*obs.shape[:2],-1)),axis=-1).reshape(2*len(obs),-1)


class Observer:
    def __init__(self, mode, setting):
        self.mode = mode
        self.setting = setting

    def fit(self,older,obs,delta):
        if self.mode == 'constant' or np.max(abs(obs[:,1]-obs[:,0])) < 1e-10:
            self.mode = 'constant'
            return self
        if self.mode == 'logistic':
            x = classifier_features(obs,delta)
            self.logistic = make_pipeline(StandardScaler(),LogisticRegression(C=self.setting,max_iter=1500))
            self.logistic.fit(x,np.tile([0,1],len(x)//2))
            return self
        self.mid = regression(np.column_stack((older,delta)),obs.mean(1),15.)
        # A gait-conditioned response uses a few measured pre-action features.
        gait = np.column_stack((older[:,:3],older[:,120:124]))
        self.gait_norm = StandardScaler().fit(gait)
        design = self.design(delta,gait)
        self.separation = Ridge(alpha=5.,fit_intercept=False).fit(design,obs[:,1]-obs[:,0])
        center,sep = self.components(older,delta)
        residuals = np.concatenate((obs[:,0]-center+sep/2,obs[:,1]-center-sep/2))
        self.scale = np.std(residuals,axis=0).clip(1e-4)
        self.precision = LedoitWolf().fit(residuals/self.scale).precision_
        return self

    def design(self,delta,gait):
        d = delta/np.array([.20,.15,.45])
        z = self.gait_norm.transform(gait).clip(-5.,5.)
        return np.column_stack((d,(d[:,:,None]*z[:,None,:]).reshape(len(d),-1)))

    def components(self,older,delta):
        gait = np.column_stack((older[:,:3],older[:,120:124]))
        return self.mid.predict(np.column_stack((older,delta))),self.separation.predict(self.design(delta,gait))

    def predict(self,older,obs,delta):
        if self.mode == 'constant':
            return np.full((len(obs),2),.5)
        if self.mode == 'logistic':
            return self.logistic.predict_proba(classifier_features(obs,delta))[:,1].reshape(-1,2)
        center,sep = self.components(older,delta)
        weighted = ((sep/self.scale)@self.precision)/self.scale
        llr = np.einsum('nbi,ni->nb',obs-center[:,None,:],weighted)
        return expit(np.clip(llr/self.setting,-30,30))


def direct_fit(a,j,kind,with_plan,alpha):
    old,obs,d = independent_inputs(a,j,kind)
    prior = a['anchor']+(.5*a['response'] if with_plan else 0)
    if alpha == 0:
        return None
    target = a['truth']-prior[:,None,:]
    return regression(features(old,obs,d,with_plan),target.reshape(-1,6),alpha)


def direct_predict(model,a,j,kind,with_plan):
    prior = a['anchor']+(.5*a['response'] if with_plan else 0)
    if model is None:
        return np.repeat(prior[:,None,:],2,axis=1)
    old,obs,d = independent_inputs(a,j,kind)
    return model.predict(features(old,obs,d,with_plan)).reshape(len(old),2,6)+prior[:,None,:]
