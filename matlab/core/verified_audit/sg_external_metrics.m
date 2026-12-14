function [r,gr] = sg_external_metrics(E,curve,labels)
% Original expert trajectories E: 3 expert x 3 time x 2 FFN values.
% Compare S/H to same experts; group references are means of original
% expert temporal differences; no synthetic ground truth or labels.
eS=zeros(3,3);eH=zeros(3,3);
for e=1:3
 for t=1:3
  mu=E(e,t,1);nu=E(e,t,2);
  eS(e,t)=(1+mu^3-nu^3)/2;eH(e,t)=mu^3+nu^3;
 end
end
zS=(1+curve(:,1).^3-curve(:,2).^3)/2;
zH=curve(:,1).^3+curve(:,2).^3;
zs=zS.';zh=zH.';
sdiff=diff(eS,1,2);hdiff=diff(eH,1,2);
zdS=diff(zs);zdH=diff(zh);
r.expert_score_state_MAE=mean(abs(reshape(eS-repmat(zs,3,1),[],1)));
r.expert_accuracy_state_MAE=mean(abs(reshape(eH-repmat(zh,3,1),[],1)));
r.expert_score_trend_MAE=mean(abs(reshape(sdiff-repmat(zdS,3,1),[],1)));
r.expert_accuracy_trend_MAE=mean(abs(reshape(hdiff-repmat(zdH,3,1),[],1)));
gr=struct([]);
for g=0:1
 ids=find(labels==g);assert(~isempty(ids));
 groupScore=mean(sdiff(ids,:),1);groupAccuracy=mean(hdiff(ids,:),1);
 ds=zdS-groupScore;dh=zdH-groupAccuracy;
 gr=sg_append_struct(gr,struct('group_label',g,'group_size',numel(ids),'weight',numel(ids)/3,...
   'score_trend_MAE',mean(abs(ds)),'accuracy_trend_MAE',mean(abs(dh)),...
   'score_trend_MSE',mean(ds.^2),'accuracy_trend_MSE',mean(dh.^2)));
end
r.worst_group_score_trend_MAE=max([gr.score_trend_MAE]);
r.worst_group_accuracy_trend_MAE=max([gr.accuracy_trend_MAE]);
r.weighted_group_score_trend_MAE=sum([gr.weight].*[gr.score_trend_MAE]);
r.weighted_group_accuracy_trend_MAE=sum([gr.weight].*[gr.accuracy_trend_MAE]);
idx=find([gr.group_size]==1);assert(numel(idx)==1);
r.singleton_score_trend_MAE=gr(idx).score_trend_MAE;
r.singleton_accuracy_trend_MAE=gr(idx).accuracy_trend_MAE;
end
