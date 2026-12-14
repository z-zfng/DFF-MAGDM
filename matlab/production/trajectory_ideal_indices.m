function [ip,im]=trajectory_ideal_indices(Z,lambda)
% Select observed complete trajectories by period-weighted S, then H.
% Input Z is [period,alternative,criterion,2], in benefit orientation.
% Distinct paths still tied on S and H are nonunique ideals. Do not use
% alternative indices to break such a tie; report the candidates instead.
lambda=lambda(:);
T=size(Z,1); A=size(Z,2); C=size(Z,3);
assert(numel(lambda)==T && size(Z,4)==2,'Invalid trajectory dimensions');
u=Z(:,:,:,1).^3; v=Z(:,:,:,2).^3;
S=(1+u-v)/2; H=u+v;
ip=zeros(1,C); im=zeros(1,C);
for c=1:C
    ps=zeros(1,A); ph=zeros(1,A);
    for a=1:A
        ps(a)=sum(lambda.*S(:,a,c));
        ph(a)=sum(lambda.*H(:,a,c));
    end
    ip(c)=pick(ps,ph,Z,c,true);
    im(c)=pick(ps,ph,Z,c,false);
end
end

function idx=pick(s,h,Z,c,positive)
if positive
    candidates=find(s==max(s));
    candidates=candidates(h(candidates)==max(h(candidates)));
    side='positive';
else
    candidates=find(s==min(s));
    candidates=candidates(h(candidates)==min(h(candidates)));
    side='negative';
end
idx=candidates(1);
for k=2:numel(candidates)
    if ~isequal(Z(:,idx,c,:),Z(:,candidates(k),c,:))
        error('SPCOCA:NonuniqueIdeal', ...
            'Nonunique %s ideal for criterion %d; tied candidates %s. Explicit reference choice required.', ...
            side,c,mat2str(candidates));
    end
end
% Identical remaining paths produce exactly the same ideal geometry.
end
