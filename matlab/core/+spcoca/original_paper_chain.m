function [terminal, details] = original_paper_chain(normalized, timeWeights, expertWeights)
%SPCOCA.ORIGINAL_PAPER_CHAIN Same-input original published chain:
%   each expert's DFFSSWA (delta=-2) --> FFWA expert aggregation.
% Original method is NOT periodwise FFWA. All calculations are MATLAB-native.
% normalized: T x E x A x C x 2, expected Smart Grid 3x3x4x9x2.
% terminal: A x C x 2, details.expert_terminal: E x A x C x 2.
assert(ndims(normalized)==5 && size(normalized,5)==2, 'Expected T x E x A x C x 2');
[T,E,N,C,~]=size(normalized);
w=double(expertWeights(:));assert(numel(w)==E && all(w>0) && abs(sum(w)-1)<1e-10);
assert(numel(timeWeights)==T && abs(sum(timeWeights(:))-1)<1e-10);
expert_terminal=zeros(E,N,C,2);
for e=1:E
    expert_t=reshape(normalized(:,e,:,:,:),[T,N,C,2]);
    one=spcoca.time_fuse_dffsswa(expert_t,timeWeights);
    expert_terminal(e,:,:,:)=reshape(one,[1,N,C,2]);
end
terminal=ffwa_over_experts(expert_terminal,w);
periodwise=zeros(T,N,C,2);
for t=1:T
    expert_period=reshape(normalized(t,:,:,:,:),[E,N,C,2]);
    periodwise(t,:,:,:)=reshape(ffwa_over_experts(expert_period,w),[1,N,C,2]);
end
details=struct('expert_terminal',expert_terminal,...
    'periodwise_ffwa',periodwise,'time_weights',timeWeights(:),'expert_weights',w);
end

function ff = ffwa_over_experts(z,w)
assert(ndims(z)==4 && size(z,4)==2 && size(z,1)==numel(w));
N=size(z,2); C=size(z,3);
u=z(:,:,:,1).^3; v=z(:,:,:,2).^3;
% Fermatean fuzzy weighted averaging, with individual expert weight w_e.
U=1-prod(bsxfun(@power,1-u,reshape(w,[],1,1)),1);
V=prod(bsxfun(@power,v,reshape(w,[],1,1)),1);
ff=cat(3,reshape(max(0,U).^(1/3),[N,C,1]),...
         reshape(max(0,V).^(1/3),[N,C,1]));
assert(max(sum(ff.^3,3),[],'all')<=1+1e-8,'Invalid published FFWA terminal');
end
