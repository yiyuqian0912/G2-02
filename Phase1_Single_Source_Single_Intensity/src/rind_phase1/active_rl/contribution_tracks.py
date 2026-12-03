"""Conservative, explicit experimental cross-window contribution association.

No truth/source count inputs. Ambiguous matches do not veto any existing track.
This is a proposal tracker, not a solved multisource posterior or identity model.
"""
import torch


class ContributionTracks:
    def __init__(self,assignment,*,maximum=8,min_overlap=.5,margin=.05):
        if maximum<1 or not 0<=min_overlap<=1 or not 0<=margin<=1:raise ValueError('Invalid association settings')
        self.assignment=assignment;self.maximum=maximum;self.min_overlap=min_overlap;self.margin=margin
        self.raw=[];self.events=[];self.ambiguous=[]

    def probabilities(self):
        return torch.stack([q/q.sum() for q in self.raw]) if self.raw else None

    @torch.no_grad()
    def update(self,fields,informative=None):
        if fields.ndim!=2 or not torch.isfinite(fields).all() or (fields<0).any():raise ValueError('Invalid fields')
        if not torch.allclose(fields.sum(1),torch.ones(len(fields),device=fields.device,dtype=fields.dtype),atol=1e-7,rtol=0):raise ValueError('Each raw window field must sum to one')
        informative=torch.ones(len(fields),device=fields.device,dtype=torch.bool) if informative is None else torch.as_tensor(informative,device=fields.device,dtype=torch.bool)
        if informative.shape!=(len(fields),):raise ValueError('Misaligned informativeness flags')
        events=[]
        for i in (~informative).nonzero().flatten().tolist():
            # Unknown location is not a veto. In particular a uniform prior
            # must never be minimized with a later informative observation.
            q=fields[i]
            if not torch.allclose(q,torch.full_like(q,1/len(q)),atol=1e-12,rtol=0):raise ValueError('Neutral fields must be uniform')
            self.ambiguous.append(q);events.append(dict(layer=i,event='constant_layer_location_unknown'))
        indices=informative.nonzero().flatten().tolist();fields=fields[informative]
        previous=self.probabilities()
        if previous is None:
            for i,q in zip(indices,fields):
                if len(self.raw)<self.maximum:self.raw.append(q.clone());events.append(dict(layer=i,event='birth',track=len(self.raw)-1))
                else:self.ambiguous.append(q);events.append(dict(layer=i,event='capacity_unresolved'))
        else:
            overlap=fields.sqrt()@previous.sqrt().T
            count,width=overlap.shape;s=count+width
            cost=torch.zeros((1,s,s),dtype=fields.dtype,device=fields.device)
            cost[0,:count,:width]=-overlap
            matched=self.assignment(cost)[0,:count].tolist()
            for row,column in enumerate(matched):
                i=indices[row]
                best=float(overlap[row].max())
                if column<width:
                    score=float(overlap[row,column]);row_other=overlap[row].clone();row_other[column]=-1
                    col_other=overlap[:,column].clone();col_other[row]=-1
                    unique=(score-float(row_other.max())>=self.margin and score-float(col_other.max())>=self.margin)
                    if score>=self.min_overlap and unique:
                        raw=torch.minimum(self.raw[column],fields[row])
                        if raw.sum()>0:
                            self.raw[column]=raw;events.append(dict(layer=i,event='matched_minimum',track=column,overlap=score));continue
                if best<self.min_overlap and len(self.raw)<self.maximum:
                    self.raw.append(fields[row].clone());events.append(dict(layer=i,event='birth',track=len(self.raw)-1,overlap=best))
                else:
                    self.ambiguous.append(fields[row]);events.append(dict(layer=i,event='ambiguous_no_veto',overlap=best))
        self.events.extend(events);return events

    def combined(self,n,device):
        p=self.probabilities();parts=[] if p is None else list(p)
        parts+=self.ambiguous
        if not parts:return torch.full((n,),1/n,device=device,dtype=torch.float64)
        # Independent contributions are summarized by maximum, never minimum.
        out=torch.stack(parts).max(0).values;return out/out.sum()
