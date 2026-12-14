function verify_temporal_topsis_ablation(repoRoot, outputDir)
% Recompute every scenario from archived S/H coordinates and independently
% count retention and agreement. The production ideal/distance code is unused.
assert(nargin==2 && isfolder(outputDir),'Pass the completed run directory.');
source=fullfile(repoRoot,'results','decision');
nodes=read_csv(source,'core_108_nodes.csv');
W=read_csv(source,'scenario_weights.csv');
reference=read_csv(source,'decision_scenarios.csv');
reference=reference(reference.method=="B_SPCOCA_Trajectory_TOPSIS",:);
T=read_csv(outputDir,'paired_scenarios.csv');
I=read_csv(outputDir,'shared_ideal_indices.csv');
V=read_csv(outputDir,'validation_summary.csv');
B=read_csv(outputDir,'baseline_scores_and_distance_decomposition.csv');
primary=load(fullfile(outputDir,'temporal_ablation.mat'), ...
    'V','Dp','Dn','varP','varN','residual','Ip','Im');
csvFamilies=read_csv(outputDir,'family_summary.csv');
csvPaired=read_csv(outputDir,'paired_retention_counts.csv');
csvAgreement=read_csv(outputDir,'ranking_agreement.csv');

identityTol=1e-12;
archiveTol=1e-10;
nearTieTol=1e-10;
checks=cell(0,4);
n=height(W);
check("Scenario count",abs(n-12160),0);
check("Unique scenario identifiers",n-numel(unique(W.scenario)),0);
check("One baseline at first position",double(W.scenario(1)~="baseline")+abs(nnz(W.family=="baseline")-1),0);
check("Frozen archive scenario order",mismatch(reference.scenario,W.scenario),0);
check("Output paired scenario order",mismatch(T.scenario,W.scenario),0);
check("Output ideal scenario order",mismatch(I.scenario,W.scenario),0);
check("Family codes match archived and output keys",mismatch(reference.family,W.family)+mismatch(T.family,W.family),0);

nodeKeys=sortrows(nodes,{'criterion','alternative','period'});
[t,a,j]=ndgrid(1:3,1:4,1:9);
check("108 complete node keys",mismatch([t(:),a(:),j(:)], ...
    nodeKeys{:,{'period','alternative','criterion'}}),0);
uvRaw=reshape(nodeKeys{:,{'mu','nu'}},3,4,9,2);
u=uvRaw(:,:,:,1).^3;
v=uvRaw(:,:,:,2).^3;
check("FFN input finite and nonnegative",nnz(~isfinite(uvRaw) | uvRaw<0),0);
check("Cubic FFN legality",max([0;u(:)+v(:)-1]),1e-9);
calculatedS=(1+u-v)/2;
calculatedH=u+v;
s=reshape(nodeKeys.S,3,4,9);
h=reshape(nodeKeys.H,3,4,9);
check("Source score agrees with FFN score",maxdiff(s,calculatedS),identityTol);
check("Source accuracy agrees with FFN accuracy",maxdiff(h,calculatedH),identityTol);
q=reshape(nodeKeys{:,{'q1','q2'}},3,4,9,2);
check("Source geometry coordinate reconstruction",maxdiff(q,cat(4,u+v/2,sqrt(3)/2*v)),identityTol);

lambdaNames=index_names("lambda",3);
weightNames=index_names("w",9);
lambda=W{:,lambdaNames};
weights=W{:,weightNames};
check("Output weights match all frozen scenarios",maxdiff(T{:,[lambdaNames,weightNames]},[lambda,weights]),0);
check("Output maximum multiplier metadata",maxdiff(T.maximum_multiplier,W.maximum_multiplier),0);
check("Period weights positive and finite",nnz(~isfinite(lambda) | lambda<=0),0);
check("Criterion weights nonnegative and finite",nnz(~isfinite(weights) | weights<0),0);
check("Period weight row sums",max(abs(sum(lambda,2)-1)),identityTol);
check("Criterion weight row sums",max(abs(sum(weights,2)-1)),identityTol);

% Choose complete observed paths lexicographically, using recomputed S/H.
% Distinct tracks still tied on both means are retained as nonunique.
[positive,negative,nonunique]=select_ideals(calculatedS,calculatedH,uvRaw,lambda);
positive(nonunique,:)=NaN;
negative(nonunique,:)=NaN;
check("Independent positive ideals vs output",mismatch(positive,I{:,index_names("positive_c",9)}),0);
check("Independent negative ideals vs output",mismatch(negative,I{:,index_names("negative_c",9)}),0);
check("Independent ideal indices vs MAT",mismatch(positive,primary.Ip)+mismatch(negative,primary.Im),0);
expectedIdealStatus=repmat("OK",n,1);
expectedIdealStatus(nonunique)="NONUNIQUE_IDEAL";
check("Nonunique ideal scenario flags",mismatch(expectedIdealStatus,T.ideal_status),0);

% Distance algebra in canonical S=(1+u-v)/2, H=u+v coordinates:
% ||q_i-q_j||^2 = (S_i-S_j)^2 + 3(H_i-H_j)^2/4.
% Distances use the separately archived S/H decimals. Time-compressed
% differences are computed from the alternative and ideal means separately.
valid=~nonunique;
[plus2,omitPlus]=sh_distances(s,h,lambda,weights,positive,valid);
[minus2,omitMinus]=sh_distances(s,h,lambda,weights,negative,valid);
dp=sqrt(plus2);
dn=sqrt(minus2);
denom=dp+dn;
scores=dn./denom;
scores(~isfinite(denom) | denom<=0)=NaN;
plusIdentity=plus2(:,:,1)-plus2(:,:,2)-omitPlus;
minusIdentity=minus2(:,:,1)-minus2(:,:,2)-omitMinus;
check("Independent positive squared distance decomposition",max_abs(plusIdentity),identityTol);
check("Independent negative squared distance decomposition",max_abs(minusIdentity),identityTol);
check("Positive and negative omitted variances nonnegative",nnz(omitPlus<0)+nnz(omitMinus<0),0);
check("Full squared distances dominate compressed",max_abs(min([plus2(:,:,1)-plus2(:,:,2),minus2(:,:,1)-minus2(:,:,2)],0)),identityTol);
% Compression remains inside the FFN triangle in cubic coordinates.
meanU=lambda*reshape(u,3,[]);
meanV=lambda*reshape(v,3,[]);
check("Compressed trajectory FFN legality",max([0;-meanU(:);-meanV(:);meanU(:)+meanV(:)-1]),identityTol);
check("Output positive distance vs independent S/H",maxdiff(primary.Dp,dp),identityTol);
check("Output negative distance vs independent S/H",maxdiff(primary.Dn,dn),identityTol);
check("Output positive omitted variance vs independent S/H",maxdiff(primary.varP,omitPlus),identityTol);
check("Output negative omitted variance vs independent S/H",maxdiff(primary.varN,omitMinus),identityTol);
check("Saved geometry identity residual consistent with saved distances", ...
    maxdiff(primary.residual,cat(3,primary.Dp(:,:,1).^2-primary.Dp(:,:,2).^2-primary.varP, ...
        primary.Dn(:,:,1).^2-primary.Dn(:,:,2).^2-primary.varN)),identityTol);
check("All saved geometry decomposition residuals",max_abs(primary.residual),identityTol);
check("Published maximum geometry residual matches MAT",abs(V.max_identity_residual-max_abs(primary.residual)),identityTol);
check("Output scores vs independent S/H",maxdiff(primary.V,scores),archiveTol);

[ranking,winner,status,minGap]=independent_ranks(scores);
near=isfinite(minGap) & minGap<=nearTieTol;
uniqueWinner=strlength(winner)>0;
strict=status=="STRICT";
selfTop=uniqueWinner & winner==winner(1,:);
selfRank=strict & strict(1,:) & ranking==ranking(1,:);
sharedTop=uniqueWinner & winner==winner(1,1);
sharedRank=strict & strict(1,1) & ranking==ranking(1,1);
referenceScores=reference{:,index_names("score_A",4)};
check("Independent Full scores vs frozen archive",maxdiff(scores(:,:,1),referenceScores),archiveTol);
check("Full MAT scores vs frozen archive",maxdiff(primary.V(:,:,1),referenceScores),archiveTol);
check("Full MATLAB score parity flags reflect frozen scores", ...
    maxdiff(T.full_archive_max_score_error,max(abs(primary.V(:,:,1)-referenceScores),[],2)),identityTol);
check("Full frozen rank and winner parity",mismatch(ranking(:,1),reference.ranking)+mismatch(winner(:,1),reference.winner),0);
check("Full frozen retention parity",mismatch(selfTop(:,1),reference.retain_top1)+mismatch(selfRank(:,1),reference.retain_full_rank),0);
check("Per-scenario reporting of archive parity", ...
    mismatch(T.full_archive_rank_match,ranking(:,1)==reference.ranking)+ ...
    mismatch(T.full_archive_retention_match,selfTop(:,1)==reference.retain_top1 & selfRank(:,1)==reference.retain_full_rank),0);
check("Validation summary scenario and exceptional counts", ...
    mismatch(V{:,{'scenario_count','archive_rank_mismatches','archive_retention_mismatches', ...
    'nonunique_ideal_count','full_non_strict_count','compressed_tie_count','compressed_undefined_count'}}, ...
    [n,nnz(ranking(:,1)~=reference.ranking), ...
     nnz(selfTop(:,1)~=reference.retain_top1 | selfRank(:,1)~=reference.retain_full_rank), ...
     nnz(nonunique),nnz(~strict(:,1)),nnz(status(:,2)=="TIE"),nnz(status(:,2)=="UNDEFINED")]),0);
check("Validation summary two baseline orders",mismatch([V.full_baseline,V.compressed_baseline],ranking(1,:)),0);
check("Validation summary acceptance and archived score residual", ...
    abs(V.quality_pass-1)+abs(V.max_archive_score_error-maxdiff(primary.V(:,:,1),referenceScores)),identityTol);
predictions=["full","compressed"];
for m=1:2
    p=predictions(m);
    check(p+" CSV positive distances",maxdiff(T{:,index_names(p+"_Dplus_A",4)},dp(:,:,m)),identityTol);
    check(p+" CSV negative distances",maxdiff(T{:,index_names(p+"_Dminus_A",4)},dn(:,:,m)),identityTol);
    check(p+" CSV scores",maxdiff(T{:,index_names(p+"_score_A",4)},scores(:,:,m)),archiveTol);
    check(p+" ranks retained without index tie-breaks",mismatch(empty_string(T.(p+"_ranking")),ranking(:,m)),0);
    check(p+" unique winners",mismatch(empty_string(T.(p+"_winner")),winner(:,m)),0);
    check(p+" strict/tie/undefined flags",mismatch(T.(p+"_status"),status(:,m)),0);
    check(p+" near tie flags",mismatch(T.(p+"_near_tie"),near(:,m)),0);
    check(p+" minimum adjacent gaps",maxdiff(T.(p+"_min_adjacent_gap"),minGap(:,m)),archiveTol);
    check(p+" four retention indicators", ...
        mismatch(T{:,cellstr(p+["_self_top1","_self_full_rank","_shared_top1","_shared_full_rank"])}, ...
        [selfTop(:,m),selfRank(:,m),sharedTop(:,m),sharedRank(:,m)]),0);
end
check("CSV omitted plus/minus by alternative",max( ...
    maxdiff(T{:,index_names("omitted_Dplus2_A",4)},omitPlus), ...
    maxdiff(T{:,index_names("omitted_Dminus2_A",4)},omitMinus)),identityTol);
check("CSV identity residuals match saved residuals",max( ...
    maxdiff(T{:,index_names("identity_plus_A",4)},primary.residual(:,:,1)), ...
    maxdiff(T{:,index_names("identity_minus_A",4)},primary.residual(:,:,2))),identityTol);
check("Baseline scores and all six squared-distance terms",maxdiff(B{:,2:end}, ...
    [reshape(scores(1,:,:),4,2),reshape(plus2(1,:,:),4,2),omitPlus(1,:).', ...
     reshape(minus2(1,:,:),4,2),omitMinus(1,:).']),identityTol);

% Recount with a fixed denominator, including every nonbaseline scenario.
families=["ALL_NONBASELINE";unique(W.family(W.family~="baseline"),'stable')];
methods=["Full trajectory TOPSIS","Time-compressed TOPSIS"];
metrics=["self_top1","self_full_rank","shared_top1","shared_full_rank"];
indicators={selfTop,selfRank,sharedTop,sharedRank};
countsFamily=cell(0,13);
countsPaired=cell(0,7);
countsAgreement=cell(0,8);
distanceLoss=cell(0,9);
sampleRows=1;
samplePosition="baseline";
for k=1:numel(families)
    family=families(k);
    mask=W.family==family;
    if k==1, mask=W.family~="baseline"; end
    nf=nnz(mask);
    if k>1
        selected=find(mask);
        sampleRows=[sampleRows;selected([1;ceil(nf/2);nf])]; %#ok<AGROW>
        samplePosition=[samplePosition;"first";"middle";"last"]; %#ok<AGROW>
    end
    for m=1:2
        count=[nnz(selfTop(mask,m)),nnz(selfRank(mask,m))];
        countsFamily(end+1,:)={family,methods(m),nf,ranking(1,m),count(1),count(2), ...
            count(1)/nf,count(2)/nf,nnz(sharedTop(mask,m)),nnz(sharedRank(mask,m)), ...
            nnz(status(mask,m)=="TIE"),nnz(status(mask,m)=="UNDEFINED"),nnz(near(mask,m))}; %#ok<AGROW>
        row=csvFamilies(csvFamilies.family==family & csvFamilies.method==methods(m),:);
        check(family+" "+predictions(m)+" all retention counts", ...
            maxdiff(row{:,{'n','self_top1','self_full_rank','shared_top1','shared_full_rank','ties','undefined','near_ties'}}, ...
                [nf,count,nnz(sharedTop(mask,m)),nnz(sharedRank(mask,m)),nnz(status(mask,m)=="TIE"), ...
                 nnz(status(mask,m)=="UNDEFINED"),nnz(near(mask,m))]),0);
        check(family+" "+predictions(m)+" retention rates", ...
            maxdiff(row{:,{'self_top1_rate','self_full_rank_rate'}},count/nf),identityTol);
        check(family+" "+predictions(m)+" retention baseline",mismatch(row.baseline_rank,ranking(1,m)),0);
    end
    for m=1:numel(metrics)
        flags=indicators{m}(mask,:);
        % Code 1 neither, 2 Full only, 3 compressed only, 4 both.
        cells=accumarray(1+flags(:,1)+2*flags(:,2),1,[4,1]);
        row=csvPaired(csvPaired.family==family & csvPaired.metric==metrics(m),:);
        result=cells([4,2,3,1]).';
        countsPaired(end+1,:)=[{family,metrics(m),nf},num2cell(result)]; %#ok<AGROW>
        check(family+" "+metrics(m)+" paired cell counts", ...
            maxdiff(row{:,{'n','both_retain','full_only','compressed_only','neither'}},[nf,result]),0);
        check(family+" "+metrics(m)+" total of four cells equals n",abs(sum(result)-nf),0);
    end
    qualified=strict(mask,1)&strict(mask,2);
    sameRank=nnz(qualified & ranking(mask,1)==ranking(mask,2));
    both=uniqueWinner(mask,1)&uniqueWinner(mask,2);
    sameTop=nnz(both & winner(mask,1)==winner(mask,2));
    result=[nf,nnz(qualified),sameRank,nnz(qualified)-sameRank,nnz(both),sameTop,nnz(both)-sameTop];
    countsAgreement(end+1,:)=[{family},num2cell(result)]; %#ok<AGROW>
    row=csvAgreement(csvAgreement.family==family,:);
    check(family+" independent method agreement counts",maxdiff(row{:,2:end},result),0);

    distanceLoss(end+1,:)=loss_row(family,"positive",nf,primary.Dp(mask,:,1).^2,primary.varP(mask,:)); %#ok<AGROW>
    distanceLoss(end+1,:)=loss_row(family,"negative",nf,primary.Dn(mask,:,1).^2,primary.varN(mask,:)); %#ok<AGROW>
end
SF=cell2table(countsFamily,'VariableNames',{'family','method','n','baseline_rank','self_top1','self_full_rank', ...
    'self_top1_rate','self_full_rank_rate','shared_top1','shared_full_rank','ties','undefined','near_ties'});
SP=cell2table(countsPaired,'VariableNames',csvPaired.Properties.VariableNames);
SG=cell2table(countsAgreement,'VariableNames',csvAgreement.Properties.VariableNames);
writetable(SF,fullfile(outputDir,'independent_family_counts.csv'));
writetable(SP,fullfile(outputDir,'independent_paired_counts.csv'));
writetable(SG,fullfile(outputDir,'independent_ranking_agreement.csv'));
L=cell2table(distanceLoss,'VariableNames',{'family','ideal','scenarios','finite_alternative_comparisons', ...
    'mean_full_squared_distance','mean_omitted_squared_distance','max_omitted_squared_distance', ...
    'omitted_fraction_of_total_full_squared_distance','min_omitted_squared_distance'});
writetable(L,fullfile(outputDir,'distance_loss_by_family.csv'));
Sample=table(W.scenario(sampleRows),W.family(sampleRows),samplePosition, ...
    'VariableNames',{'scenario','family','selected_position'});
for m=1:2
    p=predictions(m);
    Sample.(p+"_ranking")=ranking(sampleRows,m);
    for a=1:4
        Sample.(p+"_SH_score_A"+a)=scores(sampleRows,a,m);
        Sample.(p+"_absolute_score_error_A"+a)=abs(scores(sampleRows,a,m)-primary.V(sampleRows,a,m));
    end
end
Sample.max_positive_squared_identity_error=max(abs(plusIdentity(sampleRows,:)),[],2);
Sample.max_negative_squared_identity_error=max(abs(minusIdentity(sampleRows,:)),[],2);
writetable(Sample,fullfile(outputDir,'independent_sample_checks.csv'));
% Retain every exceptional scenario with its exact scores, statuses and weights.
exceptions=~valid | any(~strict | near,2) | ~T.full_archive_rank_match | ~T.full_archive_retention_match ...
    | ~isfinite(T.full_archive_max_score_error) | T.full_archive_max_score_error>archiveTol ...
    | any(abs(primary.residual)>identityTol,[2,3]);
writetable(T(exceptions,:),fullfile(outputDir,'exception_scenarios.csv'));
Audit=cell2table(checks,'VariableNames',{'check','observed_error_or_count','limit','pass'});
writetable(Audit,fullfile(outputDir,'independent_checks.csv'));
fprintf('Independent S/H verification, MATLAB %s\n',version);
fprintf('%d scenarios, %d detailed family samples, %d exact repeated weight vectors\n', ...
    n,numel(sampleRows),n-size(unique([lambda,weights],'rows'),1));
fprintf('Independent Full/compressed vs production scores %.12g / %.12g\n', ...
    maxdiff(scores(:,:,1),primary.V(:,:,1)),maxdiff(scores(:,:,2),primary.V(:,:,2)));
fprintf('Independent plus/minus squared identity residual %.12g / %.12g\n', ...
    max_abs(plusIdentity),max_abs(minusIdentity));
fprintf('Full/nonbaseline exceptions %d / %d, independent checks %d/%d passed\n', ...
    nnz(exceptions),nnz(exceptions & W.family~="baseline"),nnz(Audit.pass),height(Audit));
disp(Audit(~Audit.pass,:));
assert(all(Audit.pass),'Independent temporal TOPSIS verification failed; retain the audit.');

    function check(label,observed,limit)
        checks(end+1,:)={label,observed,limit,isfinite(observed) && observed<=limit};
    end
end

function T=read_csv(folder,name)
T=readtable(fullfile(folder,name),'Delimiter',',','TextType','string','Encoding','UTF-8');
end

function names=index_names(prefix,count)
names=cellstr(prefix+string(1:count));
end

function x=empty_string(x)
x(ismissing(x))="";
end

function count=mismatch(a,b)
if ~isequal(size(a),size(b))
    count=Inf;
elseif isnumeric(a) || islogical(a)
    count=nnz(~(a==b | (isnan(a)&isnan(b))));
else
    count=nnz(empty_string(a)~=empty_string(b));
end
end

function err=maxdiff(a,b)
if ~isequal(size(a),size(b)) || any(isnan(a)~=isnan(b) | isinf(a)~=isinf(b),'all')
    err=Inf;
else
    good=isfinite(a)&isfinite(b);
    differences=abs(a(good)-b(good));
    err=max([0;differences(:)]);
end
end

function v=max_abs(x)
v=max(abs(x),[],'all','omitnan');
end

function [positive,negative,nonunique]=select_ideals(s,h,Z,lambda)
n=size(lambda,1);
positive=zeros(n,9);
negative=positive;
nonunique=false(n,1);
for j=1:9
    scores=reshape(sum(lambda.*reshape(s(:,:,j),1,3,4),2),n,4);
    accuracies=reshape(sum(lambda.*reshape(h(:,:,j),1,3,4),2),n,4);
    for sense=[1,-1]
        signedScores=sense*scores;
        primary=signedScores==max(signedScores,[],2);
        signedAccuracies=sense*accuracies;
        signedAccuracies(~primary)=-Inf;
        eligible=primary & signedAccuracies==max(signedAccuracies,[],2);
        [~,selected]=max(eligible,[],2);
        for k=find(sum(eligible,2)>1).'
            paths=Z(:,eligible(k,:),j,:);
            nonunique(k)=nonunique(k) | ~isequal(paths,repmat(paths(:,1,:,:),1,size(paths,2),1,1));
        end
        if sense==1, positive(:,j)=selected;
        else, negative(:,j)=selected;
        end
    end
end
end

function [d2,omitted]=sh_distances(s,h,lambda,weights,indices,valid)
d2=nan(size(weights,1),4,2);
omitted=nan(size(weights,1),4);
d2(valid,:,:)=0;
omitted(valid,:)=0;
L=lambda(valid,:);
for j=1:9
    si=s(:,indices(valid,j),j).';
    hi=h(:,indices(valid,j),j).';
    sj=L*s(:,:,j);
    hj=L*h(:,:,j);
    ws=sum(L.*si,2);
    wh=sum(L.*hi,2);
    wj=weights(valid,j);
    for a=1:4
        deltaS=s(:,a,j).'-si;
        deltaH=h(:,a,j).'-hi;
        meanS=sj(:,a)-ws;
        meanH=hj(:,a)-wh;
        d2(valid,a,1)=d2(valid,a,1)+wj.*sum(L.*(deltaS.^2+.75*deltaH.^2),2);
        d2(valid,a,2)=d2(valid,a,2)+wj.*(meanS.^2+.75*meanH.^2);
        omitted(valid,a)=omitted(valid,a)+wj.*sum(L.*((deltaS-meanS).^2+.75*(deltaH-meanH).^2),2);
    end
end
end

function [rank,winner,status,gap]=independent_ranks(scores)
n=size(scores,1);
rank=strings(n,2);
winner=rank;
status=repmat("UNDEFINED",n,2);
gap=nan(n,2);
ids="A"+string(1:4);
for m=1:2
    for k=1:n
        value=scores(k,:,m);
        if any(~isfinite(value)), continue; end
        levels=flip(unique(value));
        blocks=strings(1,numel(levels));
        for a=1:numel(levels)
            blocks(a)=join(ids(value==levels(a)),"=");
        end
        rank(k,m)=join(blocks,">");
        top=value==levels(1);
        if nnz(top)==1, winner(k,m)=ids(top); end
        gap(k,m)=min(diff(sort(value)));
        status(k,m)="STRICT";
        if numel(levels)<4, status(k,m)="TIE"; end
    end
end
end

function row=loss_row(family,ideal,n,fullSquared,omitted)
use=isfinite(fullSquared)&isfinite(omitted);
f=fullSquared(use);
o=omitted(use);
if isempty(f), row={family,ideal,n,0,NaN,NaN,NaN,NaN,NaN}; return; end
fraction=NaN;
if sum(f)>0, fraction=sum(o)/sum(f); end
row={family,ideal,n,nnz(use),mean(f),mean(o),max(o),fraction,min(o)};
end
