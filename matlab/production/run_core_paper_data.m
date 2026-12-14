function run_core_paper_data(sourceMat, outputDir)
% Optimize the collective trajectories and export aggregation metrics.
if ~isfolder(outputDir),mkdir(outputDir);end
source_sha256=paper_sha256(sourceMat);
assert(strcmp(source_sha256,'5e8019a1901347bc67809bc0f25f873933a40207a55724f86bc7b691fcbeb32d'));
D=load(sourceMat);X=D.normalized_t_e_a_c_2;raw=D.raw_t_e_a_c_2;
assert(isequal(size(X),[3 3 4 9 2]));
normalized=raw; normalized(:,:,:,[1 2 6 7],:)=raw(:,:,:,[1 2 6 7],[2 1]);
assert(max(abs(normalized-X),[],'all')<1e-12);
[t,e,a,c]=ndgrid(1:3,1:3,1:4,1:9);
source=table(t(:),e(:),a(:),c(:),reshape(raw(:,:,:,:,1),[],1),reshape(raw(:,:,:,:,2),[],1), ...
 reshape(X(:,:,:,:,1),[],1),reshape(X(:,:,:,:,2),[],1), ...
 'VariableNames',{'period','expert','alternative','criterion','raw_mu','raw_nu','normalized_mu','normalized_nu'});
writetable(source,fullfile(outputDir,'raw_normalized_324.csv'));
wt=D.time_weights(:);wc=D.criterion_weights(:);
[~,details]=spcoca.original_paper_chain(X,wt,ones(3,1)/3);
methods=["Pair";"One";"State-only";"Process-only";"FFWA-periodwise";"FFWG-periodwise"];
Z=zeros(3,4,9,2,numel(methods));O=struct([]);M=struct([]);G=struct([]);N=struct([]);Erows=struct([]);
for a=1:4
 for c=1:9
  E=permute(reshape(X(:,:,a,c,:),3,3,2),[2 1 3]);
  [pair,p]=solve_cell_paper_data(E,'pair');
  [one,o]=solve_cell_paper_data(E,'one');
  labs=double(p.labels)-double('0');
  ffwa=reshape(details.periodwise_ffwa(:,a,c,:),3,2);
  u=E(:,:,1).^3;v=E(:,:,2).^3;
  ffwg=[prod(u,1).^(1/9);(1-prod(1-v,1).^(1/3)).^(1/3)].';
  paths={pair,one,p.state_endpoint_ffn,p.process_endpoint_ffn,ffwa,ffwg};
  for j=1:2
    if j==1,info=p;else,info=o;end
    info=rmfield(info,{'state_endpoint_ffn','process_endpoint_ffn'});
    row=struct('alternative',a,'criterion',c,'mode',methods(j));
    names=fieldnames(info);for f=1:numel(names),row.(names{f})=info.(names{f});end
    row.labels=string(row.labels);row.flag=string(row.flag);
    if j==1,row.max_abs_vs_frozen=max(abs(pair-reshape(D.core_frozen_t_a_c_2(:,a,c,:),3,2)),[],'all');else,row.max_abs_vs_frozen=NaN;end
    O=append(O,row);
  end
  eq=qmap(E);% E x T x 2
  for j=1:numel(methods)
   P=paths{j};assert(all(isfinite(P),'all') && min(P,[],'all')>=-1e-10 && max(sum(P.^3,2))<=1+1e-7);
   Z(:,a,c,:,j)=reshape(P,3,1,1,2);
   [diag,gr]=sg_external_metrics(E,P,labs);
   q=qmap(P);de=eq-reshape(q,1,3,2);fval=mean(sqrt(sum(sum(de.^2,3),2)/3));
   d=diff(q,1,1);loss=zeros(2,1);
   for g=0:1
    target=reshape(mean(diff(eq(labs==g,:,:),1,2),1),2,2);
    loss(g+1)=sum(labs==g)/3*sum((d-target).^2,'all')/2;
    gg=gr(g+1);gg.alternative=a;gg.criterion=c;gg.method=methods(j);gg.common_pair_L_g=loss(g+1);G=append(G,gg);
   end
   row=struct('alternative',a,'criterion',c,'method',methods(j),'objective_F',fval,'common_pair_L',max(loss));
   names=fieldnames(diag);for f=1:numel(names),row.(names{f})=diag.(names{f});end
   M=append(M,row);
   for t=1:3
    N=append(N,struct('alternative',a,'criterion',c,'period',t,'method',methods(j),'mu',P(t,1),'nu',P(t,2),'S',(1+P(t,1)^3-P(t,2)^3)/2,'H',sum(P(t,:).^3),'q1',q(t,1),'q2',q(t,2)));
    for e=1:3
     x=reshape(E(e,t,:),1,2);exq=reshape(eq(e,t,:),1,2);
     Erows=append(Erows,struct('alternative',a,'criterion',c,'period',t,'expert',e,'method',methods(j),'expert_mu',x(1),'expert_nu',x(2),'collective_mu',P(t,1),'collective_nu',P(t,2),'expert_S',(1+x(1)^3-x(2)^3)/2,'expert_H',sum(x.^3),'collective_S',(1+P(t,1)^3-P(t,2)^3)/2,'collective_H',sum(P(t,:).^3),'q_distance',norm(exq-q(t,:))));
    end
   end
  end
  fprintf('Core fresh %d/36 a%d-c%d\n',(a-1)*9+c,a,c);
 end
end
curves=Z(:,:,:,:,1);curves=reshape(curves,3,4,9,2);
% Save collective trajectories and aggregation results.
save(fullfile(outputDir,'fresh_core.mat'),'curves','Z','X','methods','O','M','G','N','Erows','raw','wt','wc','source_sha256','-v7');
T=struct2table(M);writetable(struct2table(O),fullfile(outputDir,'optimizer_diagnostics_72.csv'));
writetable(T,fullfile(outputDir,'cell_metrics_216.csv'));writetable(struct2table(G),fullfile(outputDir,'group_metrics_432.csv'));
writetable(struct2table(N),fullfile(outputDir,'trajectory_nodes_648.csv'));writetable(struct2table(Erows),fullfile(outputDir,'expert_collective_pairs_1944.csv'));
fields=fieldnames(M);fields=fields(4:end);S=struct([]);
for j=1:numel(methods)
 t=T(T.method==methods(j),:);row=struct('method',methods(j));
 for f=1:numel(fields),k=fields{f};row.(k)=mean(t.(k));row.([k '_weighted'])=sum(t.(k).*wc(t.criterion))/4;end
 S=append(S,row);
end
writetable(struct2table(S),fullfile(outputDir,'trajectory_method_summary.csv'));
fprintf('Fresh MATLAB Core results saved.\n');
end
function Q=qmap(P)
 if ismatrix(P)&&size(P,2)==2,u=P(:,1).^3;v=P(:,2).^3;Q=[u+v/2,sqrt(3)/2*v];else,u=P(:,:,1).^3;v=P(:,:,2).^3;Q=cat(3,u+v/2,sqrt(3)/2*v);end
end
function a=append(a,b)
 if isempty(a),a=b;else,a(end+1)=b;end
end
