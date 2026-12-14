function R = rank_ff_cocoso(ff,criterionWeights,alpha)
% Published Fermatean fuzzy CoCoSo.
if nargin<3,alpha=0.5;end
assert(ndims(ff)==3 && size(ff,3)==2,'Expected A x C x 2 terminal FFNs');
w=criterionWeights(:).';w=w/sum(w);assert(all(w>0) && alpha>=0 && alpha<=1);
s=(1+ff(:,:,1).^3-ff(:,:,2).^3)/2;
A=s*w.';B=sum(bsxfun(@power,s,w),2);
assert(min(A)>0 && min(B)>0,'FF-CoCoSo requires positive sums');
ka=(A+B)/sum(A+B);kb=A/min(A)+B/min(B);
kc=(alpha*A+(1-alpha)*B)/(alpha*max(A)+(1-alpha)*max(B));
K=(ka.*kb.*kc).^(1/3)+(ka+kb+kc)/3;
[~,order]=sort(K,'descend');ranks=zeros(size(K));ranks(order)=1:numel(K);
R=struct('K',K,'order',order,'ranks',ranks,'S',A,'P',B,'Ka',ka,'Kb',kb,'Kc',kc);
end
