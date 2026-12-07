"""Use the fractional RGB output of the frozen DeepBlind before final RGB8 conversion."""
import torch
from campaign_models import predict
from candidate_restore import command
from choice_cache import ANCHOR
from latent_restore import LatentRestorer
from single_rounding import RECIPE, ROOT, SingleRounding
from study_data import IDENTITY


class SingleRoundingRestorer(LatentRestorer):
    fit_root=ROOT

    @staticmethod
    def network_factory(recipe,device):
        if recipe!=RECIPE:
            raise ValueError(recipe)
        return SingleRounding().to(device)

    @torch.inference_mode()
    def anchor(self,packet):
        x,origin,motion,sensors,commands=packet
        rgb_only=(x,origin,torch.as_tensor(IDENTITY,device=x.device).expand_as(motion),
                  torch.zeros_like(sensors),torch.zeros_like(commands))
        precise=predict(ANCHOR,self.base,rgb_only).clamp(0,1)
        rounded=precise.mul(255).round()/255
        return torch.cat((rounded,precise),dim=1)


if __name__=='__main__':
    command(SingleRoundingRestorer,(RECIPE,))
