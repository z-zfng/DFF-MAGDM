function run_periodwise_operator_extension()
% Evaluate periodwise operators on the archived trajectory data.
% Run in MATLAB R2023b. Only base MATLAB + Java SHA-256 required.
root=fileparts(mfilename('fullpath')); src=fullfile(root,'source');
out=fullfile(root,'outputs_MATLAB'); if ~isfolder(out),mkdir(out);end
manifest=readtable(fullfile(root,'source_manifest.csv'),'TextType','string');
for k=1:height(manifest)
    f=fullfile(src,manifest.file(k)); assert(strcmp(sha256(f),manifest.sha256(k)), 'SHA256 mismatch: %s',f);
end
R=readtable(fullfile(src,'raw_normalized_324.csv'),'TextType','string');
N=readtable(fullfile(src,'trajectory_nodes_648.csv'),'TextType','string');
opt=detectImportOptions(fullfile(src,'optimizer_diagnostics_72.csv'),'TextType','string','Encoding','UTF-8');
opt=setvartype(opt,'labels','string');
D=readtable(fullfile(src,'optimizer_diagnostics_72.csv'),opt);
C=readtable(fullfile(src,'cell_metrics_216.csv'),'TextType','string');
B=readtable(fullfile(src,'trajectory_method_summary.csv'),'TextType','string');
S=readtable(fullfile(src,'trajectory_similarity_summary.csv'),'TextType','string');
assert(height(R)==324 && height(N)==648 && height(C)==216 && height(D)==72);
assert(height(unique(R(:,{'alternative','criterion','expert','period'})))==324);
assert(height(unique(N(:,{'alternative','criterion','period','method'})))==648);
methods=[B.method; "FFSSWA-periodwise"; "FFSSWG-periodwise"];
primaryNew=["FFDWA-theta1";"FFDWG-theta1";"FFAAWA-theta2";"FFAAWG-theta2";"GFFHM-p1-q1"];
sensitivity=["FFDWA-theta2";"FFDWG-theta2";"FFAAWA-theta3";"FFAAWG-theta3";"GFFHM-p05-q05"];
methods=[methods;primaryNew;sensitivity]; K=length(methods); delta=-2; w=ones(3,1)/3;
% Columns: selected 5.2 measures, additional MAE and per-cell similarity.
metrics=["objective_F","common_pair_L","expert_score_state_MAE","expert_accuracy_state_MAE", ...
 "expert_score_trend_MAE","expert_accuracy_trend_MAE","worst_group_score_trend_MAE", ...
 "worst_group_accuracy_trend_MAE","weighted_group_score_trend_MAE","weighted_group_accuracy_trend_MAE", ...
 "singleton_score_trend_MAE","singleton_accuracy_trend_MAE","Hamming","cubic_cosine"];
M=zeros(36,K,length(metrics)); pooledX=zeros(72,K); pooledY=zeros(72,1);
nodes=cell(36*K*3,10); groups=cell(36*K*2,8); nr=0; gr=0; ci=0;
max_oldcell=0; max_operator=0; max_domain=0; max_aa_limit=0;
% Verify idempotency, legal boundary and symmetry on deterministic test FFNs.
test_values=[0 0;1 0;0 1;.4 .7;.6 .4];
for m=[primaryNew;sensitivity].'
 for k=1:size(test_values,1)
   q=test_values(k,:);tu=repmat(q(1)^3,3,1);tv=repmat(q(2)^3,3,1);
   ret=other_operator(tu,tv,w,m);
   assert(max(abs(ret-q),[],'all')<1e-8,'Idempotency: %s',m);
 end
 tu=[.4;.1;.3];tv=[.2;.3;.4];
 ret=other_operator(tu,tv,w,m);
 perm=other_operator(tu([3 1 2]),tv([3 1 2]),w,m);
 assert(max(abs(ret-perm),[],'all')<1e-12,'Symmetry: %s',m);
end
for a=1:4
 for c=1:9
   ci=ci+1; A=R(R.alternative==a & R.criterion==c,:);
   E=zeros(3,3,2); % expert,time,FFN
   for e=1:3
      Q=sortrows(A(A.expert==e,:),'period');assert(isequal(Q.period,[1;2;3]));
      E(e,:,1)=Q.normalized_mu.';E(e,:,2)=Q.normalized_nu.';
      raw=[Q.raw_mu,Q.raw_nu]; if ismember(c,[1 2 6 7]),raw=raw(:,[2 1]);end
      assert(max(abs(raw-[Q.normalized_mu,Q.normalized_nu]),[],'all')<1e-14);
   end
   assert(min(E,[],'all')>=0 && max(sum(E.^3,3),[],'all')<=1+1e-12);
   d=D(D.alternative==a & D.criterion==c & D.mode=="Pair",:);
   assert(height(d)==1 && strlength(d.labels)==3);
   labs=double(char(d.labels))-double('0'); assert(all(ismember(labs,[0 1])) && numel(unique(labs))==2);
   u=E(:,:,1).^3; v=E(:,:,2).^3; eq=cat(3,u+v/2,sqrt(3)/2*v);
   es=(1+u-v)/2;eh=u+v;sd=diff(es,1,2);hd=diff(eh,1,2);
   % The denominator and group references do not change across methods.
   pooledY(2*ci-1:2*ci)=diff(mean(es,1)).';
   Uwa=1-pm(1-u,w,delta); Vwa=pm(v,w,delta);
   Uwg=pm(u,w,delta); Vwg=1-pm(1-v,w,delta);
   WA=[Uwa(:),Vwa(:)].^(1/3); WG=[Uwg(:),Vwg(:)].^(1/3);
   % Baseline cross-check at delta=0 (geometric-mean limit).
   A0=[1-pm(1-u,w,0);pm(v,w,0)].'.^(1/3);
   G0=[pm(u,w,0);1-pm(1-v,w,0)].'.^(1/3);
   aa0=dual_aggregate(u,v,w,"AA",1,true);
   ag0=dual_aggregate(u,v,w,"AA",1,false);
   max_aa_limit=max([max_aa_limit,max(abs(aa0-A0),[],'all'),max(abs(ag0-G0),[],'all')]);
   for j=1:K
     method=methods(j);
     if j<=height(B)
       Z=sortrows(N(N.alternative==a & N.criterion==c & N.method==method,:),'period');
       assert(isequal(Z.period,[1;2;3])); P=[Z.mu,Z.nu];
       if method=="FFWA-periodwise",max_operator=max(max_operator,max(abs(P-A0),[],'all'));end
       if method=="FFWG-periodwise",max_operator=max(max_operator,max(abs(P-G0),[],'all'));end
     elseif method=="FFSSWA-periodwise", P=WA;
     elseif method=="FFSSWG-periodwise", P=WG;
     else,P=other_operator(u,v,w,method);end
     assert(all(isfinite(P),'all') && min(P,[],'all')>=0 && max(P,[],'all')<=1+1e-12);
     max_domain=max(max_domain,max(sum(P.^3,2)-1));assert(max_domain<=1e-10);
     U=P(:,1).^3;V=P(:,2).^3;Q=[U+V/2,sqrt(3)/2*V];
     ps=(1+U-V)/2;ph=U+V;ds=diff(ps).';dh=diff(ph).';
     de=eq-reshape(Q,1,3,2);
     F=mean(sqrt(sum(sum(de.^2,3),2)/3));
     loss=zeros(2,1);gs=loss;gh=loss;weights=loss;
     for g=0:1
       ids=labs==g;weights(g+1)=sum(ids)/3;
       target=reshape(mean(diff(eq(ids,:,:),1,2),1),2,2);
       loss(g+1)=weights(g+1)*sum((diff(Q,1,1)-target).^2,'all')/2;
       gs(g+1)=mean(abs(ds-mean(sd(ids,:),1)));gh(g+1)=mean(abs(dh-mean(hd(ids,:),1)));
       gr=gr+1;groups(gr,:)={a,c,char(method),g,sum(ids),loss(g+1),gs(g+1),gh(g+1)};
     end
     A3=cat(3,u,v,1-u-v); P3=reshape([U,V,1-U-V],1,3,3);
     Hamming=mean(sum(abs(A3-P3),3)/2,'all');
     cosine=mean(sum(A3.*P3,3)./(sqrt(sum(A3.^2,3)).*sqrt(sum(P3.^2,3))),'all');
     M(ci,j,:)=reshape([F,max(loss),mean(abs(es-ps.'),'all'),mean(abs(eh-ph.'),'all'),...
       mean(abs(sd-ds),'all'),mean(abs(hd-dh),'all'),max(gs),max(gh),...
       sum(weights.*gs),sum(weights.*gh),gs(weights==1/3),gh(weights==1/3),Hamming,cosine],1,1,[]);
     if j<=height(B)
       old=C(C.alternative==a & C.criterion==c & C.method==method,:);assert(height(old)==1);
       max_oldcell=max(max_oldcell,max(abs(reshape(M(ci,j,1:12),1,[])-old{1,cellstr(metrics(1:12))})));
     end
     pooledX(2*ci-1:2*ci,j)=ds.';
     for t=1:3
       nr=nr+1;nodes(nr,:)={a,c,t,char(method),P(t,1),P(t,2),ps(t),ph(t),Q(t,1),Q(t,2)};
     end
   end
 end
end
assert(max_oldcell<1e-10 && max_operator<1e-10 && max_aa_limit<1e-10);
summary=array2table(reshape(mean(M,1),K,[]),'VariableNames',cellstr(metrics));summary=addvars(summary,methods,'Before',1,'NewVariableNames','method');
rho=zeros(K,1);
for j=1:K
 x=pooledX(:,j)-mean(pooledX(:,j));y=pooledY-mean(pooledY);rho(j)=(x.'*y)/(norm(x)*norm(y));
end
summary.trend_S_Pearson_72_meanexpert=rho;
err=0;
for j=1:height(B)
  idx=find(S.method==methods(j));assert(isscalar(idx));
  err=max([err,max(abs(summary{j,cellstr(metrics(1:12))}-B{j,cellstr(metrics(1:12))})),...
      abs(summary.Hamming(j)-S.Hamming(idx)),abs(summary.cubic_cosine(j)-S.cubic_cosine(idx)),...
      abs(summary.expert_score_state_MAE(j)-S.S_MAE(idx)),abs(summary.expert_accuracy_state_MAE(j)-S.H_MAE(idx)),...
      abs(rho(j)-S.trend_S_Pearson_72_meanexpert(idx))]);
end
assert(err<1e-10,'Archived summary mismatch');
% Cell order in M is a outer, c inner.
a=repelem((1:4)',9);c=repmat((1:9)',4,1);
cells=cell(36*K,3+length(metrics)); idx=0;
for j=1:K
 for i=1:36
   idx=idx+1;cells(idx,:)=[{a(i),c(i),char(methods(j))},num2cell(reshape(M(i,j,:),1,[]))];
 end
end
writetable(cell2table(cells,'VariableNames',cellstr(["alternative","criterion","method",metrics])),fullfile(out,'all_cell_metrics.csv'));
writetable(cell2table(nodes,'VariableNames',{'alternative','criterion','period','method','mu','nu','S','H','q1','q2'}),fullfile(out,'all_trajectory_nodes.csv'));
writetable(cell2table(groups,'VariableNames',{'alternative','criterion','method','group_label','group_size','common_pair_L_g','score_trend_MAE','accuracy_trend_MAE'}),fullfile(out,'all_group_metrics.csv'));
writetable(summary,fullfile(out,'all_method_summary.csv'));
primary=["Pair";"FFWA-periodwise";"FFWG-periodwise";"FFSSWA-periodwise";"FFSSWG-periodwise";primaryNew];
external=summary(ismember(summary.method,primary),:);
writetable(summary(ismember(summary.method,sensitivity),:),fullfile(out,'parameter_sensitivity_summary.csv'));
writetable(external,fullfile(out,'external_comparison.csv'));
% Signed differences and cellwise wins, with ties preserved (higher cosine is better).
ip=find(methods=="Pair"); rows={}; tol=1e-10;
for j=find(ismember(methods,[primary;sensitivity]) & methods~="Pair").'
 for k=1:length(metrics)
   p=M(:,ip,k); b=M(:,j,k); diffval=b-p;if metrics(k)=="cubic_cosine",diffval=-diffval;end
   rows(end+1,:)={char(methods(j)),char(metrics(k)),mean(p),mean(b),sum(diffval>tol),sum(diffval<-tol),sum(abs(diffval)<=tol)}; %#ok<AGROW>
 end
end
writetable(cell2table(rows,'VariableNames',{'baseline','metric','SPC_OCA','baseline_mean','SPC_OCA_wins','SPC_OCA_losses','ties'}),fullfile(out,'paired_cell_comparison.csv'));
save(fullfile(out,'periodwise_operator_results.mat'),'M','metrics','methods','pooledX','pooledY','delta','summary','external','max_domain','max_oldcell','max_operator','max_aa_limit','err');
fid=fopen(fullfile(out,'MATLAB_audit.txt'),'w');
fprintf(fid,'MATLAB %s\nDelta = %g\nSHA256 PASS\nArchived cell max error %.16g\nArchived summary max error %.16g\nDelta=0 FFWA/FFWG max node error %.16g\nMaximum FFN violation %.16g\nAA theta=1 algebraic limit error %.16g\nPERIODWISE_OPERATORS_MATLAB_PASS\n',version,delta,max_oldcell,err,max_operator,max_domain,max_aa_limit);fclose(fid);
disp(external(:,{'method','objective_F','common_pair_L','Hamming','cubic_cosine','expert_score_state_MAE','expert_accuracy_state_MAE','worst_group_score_trend_MAE','worst_group_accuracy_trend_MAE','trend_S_Pearson_72_meanexpert'}));
fprintf('PERIODWISE_OPERATORS_MATLAB_PASS | archived cell maxerr %.3g | summary maxerr %.3g | outputs %s\n',max_oldcell,err,out);
end
function y=pm(x,w,d)
% Power mean; boundary zeros use the correct continuous extension.
assert(all(x>=0,'all') && all(w>0) && abs(sum(w)-1)<1e-12);
zero=any(x==0,1);x(x==0)=1;
if d==0,y=exp(sum(w.*log(x),1));else,y=sum(w.*x.^d,1).^(1/d);end
y(zero)=0;
end
function h=sha256(file)
fid=fopen(file,'rb');assert(fid>=0,'Cannot open %s',file);
b=fread(fid,Inf,'*uint8');fclose(fid);
md=java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(b,'int8'));h=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end

function P=other_operator(u,v,w,method)
% u and v are cubes of ordinary FFN coordinates, experts x periods.
if startsWith(method,"FFD")
 theta=1;if endsWith(method,"theta2"),theta=2;end
 P=dual_aggregate(u,v,w,"Dombi",theta,startsWith(method,"FFDWA"));
elseif startsWith(method,"FFAA")
 theta=2;if endsWith(method,"theta3"),theta=3;end
 P=dual_aggregate(u,v,w,"AA",theta,startsWith(method,"FFAAWA"));
elseif startsWith(method,"GFFHM")
 p=1;if endsWith(method,"p05-q05"),p=.5;end
 % Kakati et al. 2024, Definition 3.1, algebraic case in Sec. 3.2.
 % p=q; all i<=j pair terms receive equal weight (expert weights equal).
 assert(all(abs(w-1/numel(w))<1e-12));
 n=size(u,1);k=n*(n+1)/2;A=ones(1,size(u,2));B=A;
 for i=1:n
   for j=i:n
     A=A.*(1-u(i,:).^p.*u(j,:).^p).^(1/k);
     B=B.*(1-(1-v(i,:)).^p.*(1-v(j,:)).^p).^(1/k);
   end
 end
 U=(1-A).^(1/(2*p));V=1-(1-B).^(1/(2*p));
 P=[U(:),V(:)].^(1/3);
else,error('Unexpected method: %s',method);end
end
function P=dual_aggregate(u,v,w,family,theta,isWA)
if isWA
 U=1-generator_mean(1-u,w,family,theta);V=generator_mean(v,w,family,theta);
else
 U=generator_mean(u,w,family,theta);V=1-generator_mean(1-v,w,family,theta);
end
P=[U(:),V(:)].^(1/3);
end
function y=generator_mean(x,w,family,theta)
% Strict-generator weighted mean; input zeros yield zero by continuity.
assert(all(x>=0 & x<=1,'all') && theta>=1);
zero=any(x==0,1);x(x==0)=1;
if family=="Dombi"
 a=(1-x)./x; y=1./(1+sum(w.*a.^theta,1).^(1/theta));
elseif family=="AA"
 a=-log(x);y=exp(-sum(w.*a.^theta,1).^(1/theta));
else,error('Unknown generator');end
y(zero)=0;
end
