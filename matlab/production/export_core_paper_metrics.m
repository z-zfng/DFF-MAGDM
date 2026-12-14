function export_core_paper_metrics(out)
% Compute trajectory similarity on (u,v,1-u-v).
E=readtable(fullfile(out,'expert_collective_pairs_1944.csv'),'TextType','string');
[A,B]=cubic_metrics(E.collective_mu,E.collective_nu,E.expert_mu,E.expert_nu);
E.cubic_Hamming=A;E.cubic_cosine=B;
E.abs_S_error=abs(E.collective_S-E.expert_S);E.abs_H_error=abs(E.collective_H-E.expert_H);
writetable(E,fullfile(out,'trajectory_similarity_pairs_1944.csv'));
D=load(fullfile(out,'fresh_core.mat'),'methods');
m=D.methods;P=struct([]);pool=struct([]);summary=struct([]);
for j=1:numel(m)
 U=E(E.method==m(j),:);row=struct('method',m(j),'Hamming',mean(U.cubic_Hamming),'cubic_cosine',mean(U.cubic_cosine),'S_MAE',mean(U.abs_S_error),'H_MAE',mean(U.abs_H_error));
 r=[];tr=[];
 for a=1:4
  for c=1:9
   V=U(U.alternative==a & U.criterion==c,:);es=zeros(3,3);
   for e=1:3
    W=sortrows(V(V.expert==e,:),'period');
    es(e,:)=W.expert_S.';cs=W.collective_S.';
    rho=pearson(cs,es(e,:));drho=pearson(diff(cs),diff(es(e,:)));
    P=append(P,struct('method',m(j),'alternative',a,'criterion',c,'expert',e,'score_Pearson_3_periods',rho,'trend_Pearson_2_increments',drho));r(end+1)=rho;tr(end+1)=drho;
   end
   d=diff(cs);ref=diff(mean(es,1));
   for k=1:2,pool=append(pool,struct('method',m(j),'alternative',a,'criterion',c,'from_period',k,'to_period',k+1,'collective_S_increment',d(k),'mean_expert_S_increment',ref(k)));end
  end
 end
 row.score_Pearson=mean(r,'omitnan');row.trend_Pearson_meanexpert=mean(tr,'omitnan');
 pp=struct2table(pool);pp=pp(pp.method==m(j),:);row.trend_S_Pearson_72_meanexpert=pearson(pp.collective_S_increment,pp.mean_expert_S_increment);
 summary=append(summary,row);
end
writetable(struct2table(P),fullfile(out,'trajectory_expert_correlations.csv'));
writetable(struct2table(pool),fullfile(out,'trajectory_pooled_trend_inputs.csv'));
writetable(struct2table(summary),fullfile(out,'trajectory_similarity_summary.csv'));
end
function [h,c]=cubic_metrics(m,n,x,y)
u=m.^3;v=n.^3;a=x.^3;b=y.^3;P=[u,v,1-u-v];Q=[a,b,1-a-b];h=sum(abs(P-Q),2)/2;c=sum(P.*Q,2)./(sqrt(sum(P.^2,2)).*sqrt(sum(Q.^2,2)));
end
function r=pearson(x,y)
x=x(:);y=y(:);x=x-mean(x);y=y-mean(y);d=norm(x)*norm(y);if d<=1e-15,r=NaN;else,r=(x.'*y)/d;end
end
function a=append(a,b)
if isempty(a),a=b;else,a(end+1)=b;end
end
