function verify_ideal_reference_ties()
% Lightweight unit test, no Core optimization and no source data.
Z=zeros(2,3,1,2);
Z(:,1,1,:)=.5; Z(:,2,1,:)=.75; Z(:,3,1,:)=.25;
[ip,im]=trajectory_ideal_indices(Z,[.5 .5]);
assert(ip==2 && im==3,'Accuracy tie-break failed');
perm=[3 1 2]; [ip,im]=trajectory_ideal_indices(Z(:,perm,:,:),[.5 .5]);
assert(perm(ip)==2 && perm(im)==3,'Permutation dependence');
Zdup=Z(:,[1 2 2 3],:,:);
[ip,im]=trajectory_ideal_indices(Zdup,[.5 .5]);
assert(isequal(Zdup(:,ip,:,:),Z(:,2,:,:)) && im==4,'Duplicate ideal mismatch');
Ztie=zeros(2,3,1,2);
Ztie(1,1,1,:)=.5; Ztie(2,1,1,:)=.75;
Ztie(1,2,1,:)=.75; Ztie(2,2,1,:)=.5;
Ztie(:,3,1,:)=.25;
caught=false;
try
    trajectory_ideal_indices(Ztie,[.5 .5]);
catch err
    caught=strcmp(err.identifier,'SPCOCA:NonuniqueIdeal');
end
assert(caught,'Distinct tied paths must be reported');
fprintf('IDEAL_REFERENCE_TIE_POLICY_MATLAB_PASS\n');
end
