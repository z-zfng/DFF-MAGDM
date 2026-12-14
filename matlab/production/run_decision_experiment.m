function run_decision_experiment(outputDir,sourceRoot,freshCoreMat)
% Compare Dynamic FF-CoCoSo and SPC-OCA trajectory-based TOPSIS.
repoRoot=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<2 || isempty(sourceRoot),sourceRoot=prepare_case_inputs(repoRoot);end
if nargin<3,freshCoreMat='';end
root=char(sourceRoot);
if nargin<1 || isempty(outputDir),outputDir=fullfile(repoRoot,'runs',char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')),'decision');end
outFile=javaObject('java.io.File',char(outputDir));refFile=javaObject('java.io.File',fullfile(root,'results'));
assert(~strcmpi(char(outFile.getCanonicalPath()),char(refFile.getCanonicalPath())), 'Do not overwrite input files');
if ~isfolder(outputDir),mkdir(outputDir);end
source=fullfile(root,'data','smartgrid_2025_source_frozen.mat');
sha=sha256_file(source);
assert(strcmp(sha,'5e8019a1901347bc67809bc0f25f873933a40207a55724f86bc7b691fcbeb32d'),'Source SHA mismatch');
S=load(source);
coreMode='frozen Core';coreSha=sha;
if ~isempty(freshCoreMat)
 F=load(freshCoreMat,'curves','source_sha256');
 assert(strcmp(F.source_sha256,sha),'Fresh Core source mismatch');
 S.core_frozen_t_a_c_2=F.curves;
 coreMode='MATLAB newly optimized Core (fixed during scenarios)';coreSha=sha256_file(freshCoreMat);
end
assert(isequal(size(S.normalized_t_e_a_c_2),[3 3 4 9 2]));
assert(isequal(size(S.core_frozen_t_a_c_2),[3 4 9 2]));
X=S.normalized_t_e_a_c_2;Z=S.core_frozen_t_a_c_2;
assert(all(isfinite(X(:))) && all(X(:)>=0) && all(sum(X.^3,5)<=1+1e-9,'all'));
assert(all(isfinite(Z(:))) && all(Z(:)>=0) && all(sum(Z.^3,4)<=1+1e-9,'all'));
weightFile=fullfile(root,'results','scenario_weights.csv');
assert(strcmp(sha256_file(weightFile),'87b584662b39a014ce683274538cf3c55c1711ffaed3579d55cb3c1c438d6885'),'Original weight design SHA mismatch');
W=readtable(weightFile,'TextType','string');
n=height(W);assert(n==12160 && numel(unique(W.scenario))==n && W.scenario(1)=="baseline");
lam=W{:,{'lambda1','lambda2','lambda3'}};
w=W{:,arrayfun(@(j)sprintf('w%d',j),1:9,'UniformOutput',false)};
assert(all(isfinite(lam(:))) && all(isfinite(w(:))) && all(lam(:)>0) && all(w(:)>=0));
assert(max(abs(sum(lam,2)-1))<1e-12 && max(abs(sum(w,2)-1))<1e-12);
assert(max(abs(lam(1,:)-S.time_weights(:).'))<1e-12 && max(abs(w(1,:)-S.criterion_weights(:).'))<1e-12);
methods=["A_Article_DFFSSWA_FFWA_CoCoSo";"B_SPCOCA_Trajectory_TOPSIS"];
scores=zeros(n,2,4);distances=zeros(n,2,4);ideals=zeros(n,2,9);
R=zeros(n*2,8);rk=strings(n*2,1);
winner=strings(n*2,1);
baseRank=zeros(2,4);
articleTerms=zeros(n,4,9,2); articleComponents=zeros(n,4,5);
tic;
for i=1:n
 [a,b,dp,dn,ip,in,term,score,plus,minus,Q,components]=decision_models(S,lam(i,:),w(i,:));
 articleTerms(i,:,:,:)=reshape(term,1,4,9,2);articleComponents(i,:,:)=reshape(components,1,4,5);
 V=[a;b];
 assert(numel(unique(b))==numel(b),'TOPSIS ties in scenario %d: strict-order retention statistics require a tie-aware reporting design.',i);
 assert(all(isfinite(V(:))), 'Nonfinite decision score at scenario %d',i);
 scores(i,:,:)=reshape(V,1,2,4);
 distances(i,:,:)=reshape([dp;dn],1,2,4);ideals(i,:,:)=reshape([ip;in],1,2,9);
 if i==1
  [~,baseRank]=sort(V,2,'descend');
  baselineTerm=term;baselineScore=score;baselinePlus=plus;baselineMinus=minus;baselineQ=Q;
 end
 for m=1:2
  k=2*(i-1)+m;[v,r]=sort(V(m,:),'descend');ref=baseRank(m,:);
  rk(k)=rankstr(r);winner(k)="A"+string(r(1));
  ng=NaN;if v(1)-v(4)>1e-14,ng=(v(1)-v(2))/(v(1)-v(4));end
  R(k,:)=[r(1)==ref(1),isequal(r,ref),isequal(sort(r(1:2)),sort(ref(1:2))),kendall(r,ref),ng,V(m,4)-V(m,3),v(1)-v(2),v(1)-v(4)];
 end
 if mod(i,1000)==0,fprintf('Calculated %d / %d scenarios\n',i,n);end
end
% Scores are independent MATLAB calculations, including all four alternatives.
T=table(repelem(W.scenario,2),repelem(W.family,2),repmat(methods,n,1),winner,rk,R(:,1),R(:,2),R(:,3),R(:,4),R(:,5),R(:,6),R(:,7),R(:,8), ...
 'VariableNames',{'scenario','family','method','winner','ranking','retain_top1','retain_full_rank','retain_top2_set','kendall_tau','normalized_gap','a4_minus_a3','top_gap','score_range'});
for a=1:4
 T.(sprintf('score_A%d',a))=reshape(permute(scores(:,:,a),[2 1]),[],1);
end
writetable(W,fullfile(outputDir,'scenario_weights.csv'));
writetable(T,fullfile(outputDir,'decision_scenarios.csv'));
D=table(W.scenario,W.family,'VariableNames',{'scenario','family'});
for a=1:4
 D.(sprintf('D_plus_A%d',a))=distances(:,1,a);D.(sprintf('D_minus_A%d',a))=distances(:,2,a);
end
for c=1:9,D.(sprintf('positive_alt_c%d',c))=ideals(:,1,c);D.(sprintf('negative_alt_c%d',c))=ideals(:,2,c);end
writetable(D,fullfile(outputDir,'trajectory_distance_ideals.csv'));
% Export full per-scenario CoCoSo intermediate terms and score components.
terms=table(W.scenario,'VariableNames',{'scenario'});
for a=1:4
 for c=1:9
  terms.(sprintf('mu_A%d_c%d',a,c))=articleTerms(:,a,c,1);
  terms.(sprintf('nu_A%d_c%d',a,c))=articleTerms(:,a,c,2);
 end
end
writetable(terms,fullfile(outputDir,'article_terminal_by_scenario.csv'));
columns={'weighted_sum','power_sum','ka','kb','kc'};
vals=array2table(reshape(permute(articleComponents,[2 1 3]),n*4,5),'VariableNames',columns);
keys=table(repelem(W.scenario,4),repmat((1:4)',n,1),'VariableNames',{'scenario','alternative'});
writetable([keys vals],fullfile(outputDir,'article_cocoso_components.csv'));
% Baseline scores and retention statistics.
B=table(repelem(methods,4),repmat("A"+string((1:4)'),2,1),reshape(squeeze(scores(1,:,:)).',[],1),repelem(T.ranking(1:2),4),repelem(T.top_gap(1:2),4),repelem(T.normalized_gap(1:2),4), ...
 'VariableNames',{'method','alternative','score','ranking','top_gap','range_normalized_top_gap'});
writetable(B,fullfile(outputDir,'baseline_scores.csv'));
families=unique(W.family,'stable');families(families=="baseline")=[];
F=cell(numel(families)*2,10);P=cell(numel(families),6);k=0;p=0;
for f=1:numel(families)
 fam=families(f);ref=T(T.family==fam & T.method==methods(1),:);
 for m=1:2
  M=T(T.family==fam & T.method==methods(m),:);k=k+1;
  F(k,:)={fam,methods(m),height(M),sum(M.retain_top1),sum(M.retain_full_rank),sum(M.retain_top2_set),mean(M.kendall_tau),min(M.kendall_tau),median(M.normalized_gap,'omitnan'),mean(M.winner=="A4")};
  if m>1
   assert(isequal(M.scenario,ref.scenario));u=logical(M.retain_top1);v=logical(ref.retain_top1);p=p+1;
   P(p,:)={fam,methods(m),sum(u&v),sum(u&~v),sum(~u&v),sum(~u&~v)};
  end
 end
end
F=cell2table(F,'VariableNames',{'family','method','n','top1','full_rank','top2','kendall_mean','kendall_min','median_normalized_gap','a4_first_rate'});
P=cell2table(P,'VariableNames',{'family','method','retain_both','new_only_retain','article_only_retain','both_change'});
writetable(F,fullfile(outputDir,'family_summary.csv'));writetable(P,fullfile(outputDir,'paired_winner_cases.csv'));
% Normalized evaluations and collective trajectory nodes.
raw=cell(324,9);k=0;
for t=1:3,for e=1:3,for a=1:4,for c=1:9
 k=k+1;mu=X(t,e,a,c,1);nu=X(t,e,a,c,2);raw(k,:)={t,e,a,c,mu,nu,(1+mu^3-nu^3)/2,mu^3+nu^3,1-mu^3-nu^3};
end,end,end,end
writetable(cell2table(raw,'VariableNames',{'period','expert','alternative','criterion','mu','nu','S','H','hesitation_cube'}),fullfile(outputDir,'expert_324_normalized_ffn.csv'));
cur=cell(108,10);k=0;
for t=1:3,for a=1:4,for c=1:9
 k=k+1;mu=Z(t,a,c,1);nu=Z(t,a,c,2);cur(k,:)={t,a,c,mu,nu,(1+mu^3-nu^3)/2,mu^3+nu^3,1-mu^3-nu^3,baselineQ(t,a,c,1),baselineQ(t,a,c,2)};
end,end,end
writetable(cell2table(cur,'VariableNames',{'period','alternative','criterion','mu','nu','S','H','hesitation_cube','q1','q2'}),fullfile(outputDir,'core_108_nodes.csv'));
% Exact baseline A4-A3 logit contributions: period, attribute, S/H.
[~,~,dp,dn,ip,in]=decision_models(S,lam(1,:),w(1,:));
Lminus=logmean(dn(4)^2,dn(3)^2);Lplus=logmean(dp(4)^2,dp(3)^2);
C=zeros(3,9,2);Arows=cell(27,5);k=0;
U=Z(:,:,:,1).^3;V=Z(:,:,:,2).^3;SS=(1+U-V)/2;HH=U+V;
for t=1:3,for c=1:9
 wt=lam(1,t)*w(1,c);coords={SS,HH};factor=[1 .75];
 for h=1:2
  y=coords{h};m=(y(t,4,c)-y(t,in(c),c))^2-(y(t,3,c)-y(t,in(c),c))^2;
  p=(y(t,4,c)-y(t,ip(c),c))^2-(y(t,3,c)-y(t,ip(c),c))^2;
  C(t,c,h)=.5*wt*factor(h)*(m/Lminus-p/Lplus);
 end
 k=k+1;Arows(k,:)={t,c,C(t,c,1),C(t,c,2),sum(C(t,c,:))};
end,end
logitGap=log(dn(4)/dp(4))-log(dn(3)/dp(3));assert(abs(sum(C,'all')-logitGap)<1e-10);
writetable(cell2table(Arows,'VariableNames',{'period','criterion','S_contribution','H_contribution','total_contribution'}),fullfile(outputDir,'baseline_A4_A3_attribution.csv'));
% Marginal contributions by period, criterion and component.
ct=reshape(sum(C,2),3,2);cc=reshape(sum(C,1),9,2);
writetable(table((1:3)',ct(:,1),ct(:,2),sum(ct,2),'VariableNames',{'period','S_contribution','H_contribution','total_contribution'}),fullfile(outputDir,'attribution_period.csv'));
writetable(table((1:9)',cc(:,1),cc(:,2),sum(cc,2),'VariableNames',{'criterion','S_contribution','H_contribution','total_contribution'}),fullfile(outputDir,'attribution_criterion.csv'));
writetable(table(["S";"H"],reshape(sum(sum(C,1),2),2,1),'VariableNames',{'component','contribution'}),fullfile(outputDir,'attribution_SH.csv'));
% Baseline original method terminal FFN: every a-c cell; not a TOPSIS input.
tr=cell(36,5);k=0;
for a=1:4,for c=1:9
 k=k+1;tr(k,:)={a,c,baselineTerm(a,c,1),baselineTerm(a,c,2),baselineScore(a,c)};
end,end
writetable(cell2table(tr,'VariableNames',{'alternative','criterion','mu','nu','S'}),fullfile(outputDir,'article_baseline_terminal_36.csv'));
% Baseline ideal node coordinates and exact distance components.
[t,c]=ndgrid(1:3,1:9);
I=table(t(:),c(:),reshape(in(c),[],1),reshape(ip(c),[],1), ...
 'VariableNames',{'period','criterion','negative_alt','positive_alt'});
I.positive_q1=reshape(baselinePlus(:,:,1),[],1);I.positive_q2=reshape(baselinePlus(:,:,2),[],1);
I.negative_q1=reshape(baselineMinus(:,:,1),[],1);I.negative_q2=reshape(baselineMinus(:,:,2),[],1);
writetable(I,fullfile(outputDir,'baseline_ideal_27_nodes.csv'));
periodWeight=reshape(lam(1,:),3,1,1).*reshape(w(1,:),1,1,9);
Pdist=sum((baselineQ-reshape(baselinePlus,3,1,9,2)).^2,4).*periodWeight;
Ndist=sum((baselineQ-reshape(baselineMinus,3,1,9,2)).^2,4).*periodWeight;
assert(max(abs(reshape(sum(Pdist,[1 3]),1,4)-dp.^2))<1e-12);
assert(max(abs(reshape(sum(Ndist,[1 3]),1,4)-dn.^2))<1e-12);
[t,a,c]=ndgrid(1:3,1:4,1:9);
distanceCells=table(t(:),a(:),c(:),Pdist(:),Ndist(:), ...
 'VariableNames',{'period','alternative','criterion','positive_weighted_squared','negative_weighted_squared'});
writetable(distanceCells,fullfile(outputDir,'baseline_distance_108_cells.csv'));
% Save the numerical results.
save(fullfile(outputDir,'matlab_experiment_arrays.mat'),'W','scores','distances','ideals','methods','X','Z','coreMode','coreSha','baselineTerm','baselineScore','baselinePlus','baselineMinus','baselineQ','C','logitGap','articleTerms','articleComponents','I','distanceCells', ...
 'T','F','P','B','-v7');
manifest=struct('source_sha256',sha,'scenario_design_sha256',sha256_file(weightFile),'scenarios',n,'method_rows',height(T),'mode',coreMode,'core_input_sha256',coreSha,'runtime_seconds',toc,'matlab_version',version);
fid=fopen(fullfile(outputDir,'matlab_run_manifest.json'),'w');fprintf(fid,'%s\n',jsonencode(manifest));fclose(fid);
fprintf('MATLAB_DATA_EXPORTED scenarios=%d method_rows=%d\n',n,height(T));disp(B);disp(F);
end

function v=kendall(a,b)
 inva=zeros(1,4);invb=inva;inva(a)=1:4;invb(b)=1:4;v=0;
 for i=1:3,for j=i+1:4,v=v+sign((inva(i)-inva(j))*(invb(i)-invb(j)));end,end
 v=v/6;
end
function r=rankstr(a)
 r=strjoin("A"+string(a),">");
end
function y=logmean(a,b)
 if abs(a-b)<1e-11*max(a,b),y=(a+b)/2;else,y=(a-b)/(log(a)-log(b));end
end
function h=sha256_file(p)
 fid=fopen(p,'rb');assert(fid>=0);c=onCleanup(@()fclose(fid));u=fread(fid,inf,'*uint8');md=java.security.MessageDigest.getInstance('SHA-256');md.update(typecast(u,'int8'));h=lower(reshape(dec2hex(typecast(md.digest,'uint8'),2).',1,[]));
end

function [a,b,dp,dn,ipAll,inAll,term,score,plus,minus,Q,components]=decision_models(S,lam,w)
X=S.normalized_t_e_a_c_2;
z=S.core_frozen_t_a_c_2;
nAlt=size(X,3);
score=zeros(nAlt,9);term=zeros(nAlt,9,2);
% Original article: each expert temporal DFFSSWA at delta=-2, then FFWA across experts.
for alt=1:nAlt
    for cc=1:9
        tmp_u=zeros(1,3);tmp_v=zeros(1,3);
        for expert=1:3
            u=squeeze(X(:,expert,alt,cc,1)).^3;
            v=squeeze(X(:,expert,alt,cc,2)).^3;
            if any(1-u==0); t1=0;else; t1=1/sqrt(sum(lam(:)./((1-u).^2)));end
            if any(v==0); t2=0;else; t2=1/sqrt(sum(lam(:)./(v.^2)));end
            tmp_u(expert)=1-t1;tmp_v(expert)=t2;
        end
        U=1-prod(1-tmp_u)^(1/3);V=prod(tmp_v)^(1/3);
        score(alt,cc)=(1+U-V)/2;
        term(alt,cc,:)=reshape([U^(1/3),V^(1/3)],1,1,2);
    end
end
A=score*w(:);
B=sum(score.^w,2);
ka=(A+B)/sum(A+B);
kb=A/min(A)+B/min(B);
kc=(A+B)/(max(A)+max(B));
a=(ka.*kb.*kc).^(1/3)+(ka+kb+kc)/3;
a=a(:)';
components=[A B ka kb kc];
% SPC-OCA trajectory-based TOPSIS.
mu=z(:,:,:,1);nu=z(:,:,:,2);
% These q values are the original FFN cubic equilateral embedding, T x A x C.
u=mu.^3;v=nu.^3;
Q=zeros(3,nAlt,9,2);
Q(:,:,:,1)=u+v/2;Q(:,:,:,2)=sqrt(3)/2*v;
plus=zeros(3,9,2);minus=zeros(3,9,2);
[ipAll,inAll]=trajectory_ideal_indices(z,lam);
for cc=1:9
    ip=ipAll(cc);in=inAll(cc);
    for t=1:3
        for d=1:2
            plus(t,cc,d)=Q(t,ip,cc,d);
            minus(t,cc,d)=Q(t,in,cc,d);
        end
    end
end
sp=zeros(1,nAlt);sm=zeros(1,nAlt);
for t=1:3
 for cc=1:9
  for d=1:2
    wt=lam(t)*w(cc);
    for alt=1:nAlt
        dx=Q(t,alt,cc,d)-minus(t,cc,d);
        sp(alt)=sp(alt)+wt*(Q(t,alt,cc,d)-plus(t,cc,d))^2;
        sm(alt)=sm(alt)+wt*dx^2;
    end
  end
 end
end
dp=sqrt(sp);dn=sqrt(sm);
b=dn./(dn+dp);
end
