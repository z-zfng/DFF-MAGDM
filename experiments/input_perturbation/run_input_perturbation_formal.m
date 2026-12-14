function run_input_perturbation_formal(repo,outDir,archiveCommit)
% Smart Grid input perturbation independent formal experiment. MATLAB only; does not modify frozen Core.
% Run from repository root; outputs must be a new directory.
if nargin<1 || isempty(repo), repo=pwd; end
if nargin<2 || isempty(outDir)
    outDir=fullfile(repo,'runs',['input_formal_' datestr(now,'yyyymmdd_HHMMSS')]);
end
assert(~isfolder(outDir) && ~isfile(outDir),'Output directory already exists');
mkdir(outDir);
diary(fullfile(outDir,'run.log')); cleanup=onCleanup(@()diary('off')); %#ok<NASGU>
prod=fullfile(repo,'matlab','production');
core=fullfile(repo,'matlab','core');
addpath(core,'-begin'); addpath(prod,'-begin');
assert(strcmp(which('solve_cell_paper_data'),fullfile(prod,'solve_cell_paper_data.m')));
assert(strcmp(which('trajectory_ideal_indices'),fullfile(prod,'trajectory_ideal_indices.m')));
assert(strcmp(which('spcoca.original_paper_chain'),fullfile(core,'+spcoca','original_paper_chain.m')));
assert(strcmp(which('spcoca.rank_ff_cocoso'),fullfile(core,'+spcoca','rank_ff_cocoso.m')));
assert(strcmp(which('spcoca.time_fuse_dffsswa'),fullfile(core,'+spcoca','time_fuse_dffsswa.m')));
fprintf('MATLAB %s\n',version); disp(ver('optim'));
root=prepare_case_inputs(repo);
source=fullfile(root,'data','smartgrid_2025_source_frozen.mat');
sourceSHA=paper_sha256(source);
D=load(source); raw=D.raw_t_e_a_c_2;
assert(isequal(size(raw),[3 3 4 9 2]));
check_ffn(raw,5);
wt=D.time_weights(:); wc=D.criterion_weights(:);
assert(all(wt>0)&&all(wc>0)&&abs(sum(wt)-1)<1e-12&&abs(sum(wc)-1)<1e-12);
assert(max(abs(normalize(raw)-D.normalized_t_e_a_c_2),[],'all')<1e-12);
% Radius in cubic equilateral geometry (triangle side = 1), not raw degree %.
% Uniform disk proposals; closest-point projection only if outside.
% Common directions and radii for all three severity levels; paired methods.
rng(20261206,'twister'); reps=100; radii=[.05 .10 .20]; n=1+reps*numel(radii);
theta=2*pi*rand(324,reps); rho=sqrt(rand(324,reps));
noise=cat(3,rho.*cos(theta),rho.*sin(theta));
rawInputs=zeros(3,3,4,9,2,n); rawInputs(:,:,:,:,:,1)=raw;
Z=nan(3,4,9,2,n); term=nan(4,9,2,n); scores=nan(n,2,4);
Dp=nan(n,4); Dn=Dp; ideals=nan(n,2,9);
cellInfo=cell(n,4,9); cellError=strings(n,4,9); labels=strings(n,4,9);
status=repmat("not_run",n,2); explanation=strings(n,2);
lvl=zeros(n,1); rep=zeros(n,1); perturbRMS=zeros(n,1);
perturbMean=zeros(n,1); perturbMax=zeros(n,1); projected=zeros(n,1);
for l=1:numel(radii)
    for r=1:reps
        s=1+(l-1)*reps+r; lvl(s)=l; rep(s)=r;
        [rawInputs(:,:,:,:,:,s),dist,projected(s)]=perturb(raw,radii(l),reshape(noise(:,r,:),324,2));
        perturbRMS(s)=sqrt(mean(dist.^2)); perturbMean(s)=mean(dist); perturbMax(s)=max(dist);
        check_ffn(rawInputs(:,:,:,:,:,s),5);
    end
end
% Save inputs BEFORE optimization, including every planned trial.
save(fullfile(outDir,'design_inputs.mat'),'rawInputs','noise','radii','reps','lvl','rep','wt','wc','sourceSHA','-v7');
scenario=(0:n-1)'; radius=[0;reshape(radii(lvl(2:end)),[],1)];
design=table(scenario,lvl,rep,radius,perturbRMS,perturbMean,perturbMax,projected, ...
    'VariableNames',{'scenario','level','repeat','radius','input_q_rms','input_q_mean','input_q_max','projected_nodes'});
writetable(design,fullfile(outDir,'scenario_design.csv'));
% Optimize every perturbed cell independently.
for s=1:n
    X=normalize(rawInputs(:,:,:,:,:,s));
    try
        A=spcoca.original_paper_chain(X,wt,ones(3,1)/3);
        check_ffn(A,3); dec=spcoca.rank_ff_cocoso(A,wc,.5);
        term(:,:,:,s)=A; scores(s,1,:)=reshape(dec.K,1,1,4);
        status(s,1)=score_status(dec.K);
    catch err
        status(s,1)="error"; explanation(s,1)=string(err.identifier)+": "+string(err.message);
    end
    allCells=true;
    for a=1:4
        for c=1:9
            % E x T x degree. Recompute groups, endpoints and entire optimization.
            E=permute(reshape(X(:,:,a,c,:),3,3,2),[2 1 3]);
            try
                [P,info]=solve_cell_paper_data(E,'pair'); check_ffn(P,2,1e-7);
                Z(:,a,c,:,s)=reshape(P,3,1,1,2);
                cellInfo{s,a,c}=info; labels(s,a,c)=string(info.labels);
            catch err
                allCells=false; cellError(s,a,c)=string(err.identifier)+": "+string(err.message);
                fprintf(2,'Cell failure scenario=%d a=%d c=%d %s\n',s-1,a,c,err.message);
            end
        end
    end
    if allCells
        try
            [b,dp,dn,ip,in]=trajectory_scores(Z(:,:,:,:,s),wt,wc);
            scores(s,2,:)=reshape(b,1,1,4); Dp(s,:)=dp; Dn(s,:)=dn;
            ideals(s,1,:)=reshape(ip,1,1,9); ideals(s,2,:)=reshape(in,1,1,9);
            status(s,2)=score_status(b);
        catch err
            status(s,2)="error"; explanation(s,2)=string(err.identifier)+": "+string(err.message);
        end
    else
        status(s,2)="error"; explanation(s,2)="One or more cell solves failed; see cell_diagnostics.csv";
    end
    fprintf('Scenario %d/%d level=%d repeat=%d: %s / %s\n',s-1,n-1,lvl(s),rep(s),status(s,1),status(s,2));
    if s==1 || mod(s-1,5)==0 || s==n
        save(fullfile(outDir,'checkpoint.mat'),'s','scores','Z','term','Dp','Dn','ideals','cellInfo','cellError','labels','status','explanation','-v7');
    end
    if s==1
        assert(all(status(1,:)=="ok"),'Baseline failed; inspect checkpoint and log');
        for m=1:2
            [~,rank0]=sort(reshape(scores(1,m,:),1,4),'descend');
            assert(isequal(rank0,[4 3 1 2]),'Baseline ranking differs from formal archive');
        end
        % Compare newly calculated scores with formal archive; never replace with it.
        arc=fullfile(repo,'results','decision','baseline_scores.csv');
        T=readtable(arc,'TextType','string'); anames=["A_Article_DFFSSWA_FFWA_CoCoSo","B_SPCOCA_Trajectory_TOPSIS"];
        baselineError=zeros(2,1);
        for m=1:2
            v=zeros(1,4);
            for a=1:4
                ix=T.method==anames(m) & T.alternative=="A"+string(a);
                assert(nnz(ix)==1); v(a)=T.score(ix);
            end
            baselineError(m)=max(abs(v-reshape(scores(1,m,:),1,4)));
        end
        writetable(table(anames',baselineError,'VariableNames',{'method','max_abs_score_difference'}),fullfile(outDir,'baseline_archive_check.csv'));
    end
end
% All planned rows retained. Tied or failed scores never become strict ranks.
methods=["Dynamic_FF_CoCoSo","SPC_OCA_Trajectory_TOPSIS"];
rows=cell(n*2,14); pos=0;
ret1=nan(n,2); retfull=nan(n,2); tau=nan(n,2);
zs=nan(n,1); gs=nan(n,1);
for s=1:n
    if all(strlength(reshape(labels(s,:,:),[],1))>0)
        gs(s)=mean(reshape(labels(s,:,:)~=labels(1,:,:),[],1));
        v=qmap(reshape(Z(:,:,:,:,s),108,2))-qmap(reshape(Z(:,:,:,:,1),108,2));
        zs(s)=sqrt(mean(sum(v.^2,2)));
    end
    for m=1:2
        k=reshape(scores(s,m,:),1,4); order=""; winner=""; gap=NaN;
        if status(s,m)=="ok"
            [v,r]=sort(k,'descend'); order=strjoin("A"+string(r),">"); winner="A"+string(r(1));
            ret1(s,m)=r(1)==4; retfull(s,m)=isequal(r,[4 3 1 2]); gap=v(1)-v(2);
            inv=zeros(1,4); inv(r)=1:4; ref=[3 4 2 1]; z=0;
            for i=1:3, for j=i+1:4, z=z+sign((inv(i)-inv(j))*(ref(i)-ref(j))); end, end
            tau(s,m)=z/6;
        end
        pos=pos+1;rows(pos,:)={s-1,lvl(s),rep(s),methods(m),status(s,m),explanation(s,m),winner,order,ret1(s,m),retfull(s,m),tau(s,m),gap,k(4)-k(3),perturbRMS(s)};
    end
end
R=cell2table(rows,'VariableNames',{'scenario','level','repeat','method','status','message','winner','ranking','retain_top1','retain_full_rank','kendall_tau','top_gap','A4_minus_A3','input_q_rms'});
for a=1:4, R.("score_A"+string(a))=reshape(scores(:,:,a).',[],1); end
writetable(R,fullfile(outDir,'scenario_results.csv'));
writetable(table(scenario,zs,gs,'VariableNames',{'scenario','collective_q_rms','group_change_fraction'}),fullfile(outDir,'trajectory_changes.csv'));
% Keep all solver states, including degenerate cases and non-positive flags.
cr=cell(n*36,14); k=0;
for s=1:n, for a=1:4, for c=1:9
    k=k+1; i=cellInfo{s,a,c}; f=nan(1,8); flag=""; label=""; message=cellError(s,a,c);
    if ~isempty(i)
        f=[i.F,i.L,i.t,i.main_exitflag,i.process_lift_exitflag,i.final_lift_exitflag,i.max_ffn_violation,i.max_final_epigraph_violation];
        flag=string(i.flag); label=string(i.labels);
    end
    cr(k,:)=[{s-1,a,c,flag,label,message},num2cell(f)];
end,end,end
CT=cell2table(cr,'VariableNames',{'scenario','alternative','criterion','flag','labels','error','F','L','t','main_exitflag','process_lift_exitflag','final_lift_exitflag','ffn_violation','epigraph_violation'});
writetable(CT,fullfile(outDir,'cell_diagnostics.csv'));
S=cell(numel(radii)*2,10); P=cell(numel(radii),11); k=0;
for l=1:numel(radii)
    ids=lvl==l; valid=ids & all(status=="ok",2);
    for m=1:2
        k=k+1; ok=ids & status(:,m)=="ok"; nOK=nnz(ok);
        S(k,:)={l,radii(l),methods(m),nnz(ids),nOK,nnz(ids&status(:,m)=="tie"),nnz(ids&status(:,m)=="error"),sum(ret1(ok,m)),sum(retfull(ok,m)),mean(tau(ok,m))};
    end
    u=ret1(valid,1); v=ret1(valid,2); f=retfull(valid,1); g=retfull(valid,2);
    P(l,:)={l,radii(l),nnz(ids),nnz(valid),nnz(u==1&v==1),nnz(u==0&v==1),nnz(u==1&v==0),nnz(u==0&v==0),nnz(f==1&g==1),nnz(f==0&g==1),nnz(f==1&g==0)};
end
writetable(cell2table(S,'VariableNames',{'level','radius','method','planned','strict_valid','tied','failed','retained_top1','retained_full','mean_kendall'}),fullfile(outDir,'level_summary.csv'));
writetable(cell2table(P,'VariableNames',{'level','radius','planned','paired_strict_valid','top1_both','top1_proposed_only','top1_article_only','top1_neither','full_both','full_proposed_only','full_article_only'}),fullfile(outDir,'paired_summary.csv'));
save(fullfile(outDir,'formal_arrays.mat'),'rawInputs','noise','radii','lvl','rep','scores','Z','term','Dp','Dn','ideals','cellInfo','cellError','labels','status','explanation','ret1','retfull','tau','wt','wc','sourceSHA','-v7');
% Capture exact source and code hashes.
codeFiles={mfilename('fullpath'),fullfile(prod,'solve_cell_paper_data.m'),fullfile(prod,'trajectory_ideal_indices.m'),fullfile(prod,'prepare_case_inputs.m'),fullfile(core,'+spcoca','original_paper_chain.m'),fullfile(core,'+spcoca','time_fuse_dffsswa.m'),fullfile(core,'+spcoca','rank_ff_cocoso.m')};
codeFiles{1}=[codeFiles{1} '.m']; hashes=strings(numel(codeFiles),1); names=hashes;
for i=1:numel(codeFiles), hashes(i)=string(paper_sha256(codeFiles{i})); [~,name,ext]=fileparts(codeFiles{i}); names(i)=string(name)+string(ext); end
writetable(table(names,hashes,'VariableNames',{'file','sha256'}),fullfile(outDir,'code_SHA256.csv'));
[gitStatus,gitHead]=system(sprintf('git -C "%s" rev-parse HEAD',repo));
if nargin>=3 && ~isempty(archiveCommit)
    archiveCommit=char(archiveCommit);
    assert(~isempty(regexp(archiveCommit,'^[0-9a-f]{40}$','once')),'Expected the pinned GitHub archive SHA');
    if gitStatus==0
        assert(strcmp(strtrim(gitHead),archiveCommit),'Checkout differs from pinned archive SHA');
    end
    gitHead=archiveCommit;
elseif gitStatus~=0
    gitHead='unavailable';
end
manifest=struct('source_sha256',sourceSHA,'git_commit',strtrim(gitHead),'seed',20261206,'repeats_per_level',reps,'radii',radii,'planned_nonbaseline',n-1,'strict_pairs',nnz(all(status(2:end,:)=="ok",2)),'matlab_version',version,'fixed_weights',true,'core_reoptimized',true,'status','independent formal batch; numerical QA separate');
fid=fopen(fullfile(outDir,'run_manifest.json'),'w'); assert(fid>=0); fprintf(fid,'%s\n',jsonencode(manifest)); fclose(fid);
fprintf('FORMAL_INPUT_RUN_COMPLETE planned=%d strict_pairs=%d; not a numerical quality PASS.\n',n-1,nnz(all(status(2:end,:)=="ok",2)));
end

function X=normalize(raw)
X=raw; X(:,:,:,[1 2 6 7],:)=raw(:,:,:,[1 2 6 7],[2 1]);
end

function check_ffn(x,dim,tol)
if nargin<3,tol=1e-10;end
assert(all(isfinite(x),'all') && min(x,[],'all')>=0 && max(x,[],'all')<=1+tol && max(sum(x.^3,dim),[],'all')<=1+tol,'Illegal FFN');
end

function q=qmap(x)
u=x(:,1).^3; v=x(:,2).^3; q=[u+v/2,sqrt(3)*v/2];
end

function [Y,d,numProj]=perturb(raw,r,noise)
q=qmap(reshape(raw,324,2)); x=q+r*noise; y=x;
V=[0 0;1 0;.5 sqrt(3)/2]; numProj=0;
for j=1:size(x,1)
    z=x(j,:); v=2*z(2)/sqrt(3); u=z(1)-v/2;
    if u<0 || v<0 || u+v>1
        numProj=numProj+1; best=inf;
        for k=1:3
            a=V(k,:); b=V(mod(k,3)+1,:); e=b-a;
            t=max(0,min(1,dot(z-a,e)/dot(e,e))); p=a+t*e;
            dd=sum((z-p).^2);
            if dd<best,best=dd;y(j,:)=p;end
        end
    end
end
% Remove only roundoff at the boundary of the projected closed triangle.
v=2*y(:,2)/sqrt(3); u=y(:,1)-v/2;
assert(min([u;v])>=-1e-12 && max(u+v)<=1+1e-12);
u=max(0,u);v=max(0,v); den=max(1,u+v);u=u./den;v=v./den;
ff=[u.^(1/3),v.^(1/3)]; Y=reshape(ff,size(raw));
d=sqrt(sum((qmap(ff)-q).^2,2));assert(max(d)<=r+1e-10);
end

function [b,dp,dn,ip,in]=trajectory_scores(Z,wt,wc)
% Exact production definitions; no state-process projection candidate.
[ip,in]=trajectory_ideal_indices(Z,wt);
u=Z(:,:,:,1).^3;v=Z(:,:,:,2).^3;
Q=cat(4,u+v/2,sqrt(3)*v/2);
sp=zeros(1,4);sm=sp;
for a=1:4,for c=1:9,for t=1:3
    pp=reshape(Q(t,a,c,:)-Q(t,ip(c),c,:),1,2);
    mm=reshape(Q(t,a,c,:)-Q(t,in(c),c,:),1,2);
    sp(a)=sp(a)+wt(t)*wc(c)*sum(pp.^2);
    sm(a)=sm(a)+wt(t)*wc(c)*sum(mm.^2);
end,end,end
dp=sqrt(sp);dn=sqrt(sm);assert(all(dp+dn>0),'Coincident ideals, undefined TOPSIS');
b=dn./(dn+dp);
end

function s=score_status(v)
assert(all(isfinite(v),'all'),'Nonfinite score');
if numel(unique(v))~=numel(v),s="tie";else,s="ok";end
end
