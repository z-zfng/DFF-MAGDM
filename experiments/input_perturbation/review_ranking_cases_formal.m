function review_ranking_cases_formal(repo,outDir)
% Additional diagnostic replays using only the saved formal-batch inputs.
% Selection is mechanical: largest main first-order metric or smallest
% positive adjacent/leader gap. No selected configuration replaces a run.
assert(strcmp(version('-release'),'2023b'));
prod=fullfile(repo,'matlab','production');
core=fullfile(repo,'matlab','core');
addpath(core,'-begin');
addpath(prod,'-begin');
assert(strcmp(which('solve_cell_paper_data'),fullfile(prod,'solve_cell_paper_data.m')));
assert(strcmp(which('trajectory_ideal_indices'),fullfile(prod,'trajectory_ideal_indices.m')));
assert(strcmp(which('spcoca.original_paper_chain'),fullfile(core,'+spcoca','original_paper_chain.m')));
diary(fullfile(outDir,'ranking_review_run.log'));
logCleanup=onCleanup(@()diary('off')); %#ok<NASGU>

A=load(fullfile(outDir,'formal_arrays.mat'));
Q=readtable(fullfile(outDir,'solver_ranking_review_cases.csv'),'TextType','string');
assert(numel(A.lvl)==301 && height(Q)<=6);
n=numel(A.lvl);
methods=["Dynamic_FF_CoCoSo","SPC_OCA_Trajectory_TOPSIS"];
nearest=cell(12,10);
row=0;
for side=1:2
    for l=1:3
        ok=find(A.lvl==l & A.status(:,side)=="ok");
        if isempty(ok), continue; end
        x=reshape(A.scores(ok,side,:),[],4);
        [ranked,order]=sort(x,2,'descend');
        gaps=-diff(ranked,1,2);
        [values,where]=min(gaps,[],2);
        [smallest,i]=min(values);
        row=row+1;
        nearest(row,:)={l,methods(side),"minimum_adjacent_gap",ok(i)-1,A.rep(ok(i)),...
            smallest,order(i,where(i)),order(i,where(i)+1),rankText(order(i,:)),numel(ok)};
        [smallest,i]=min(gaps(:,1));
        row=row+1;
        nearest(row,:)={l,methods(side),"minimum_top_gap",ok(i)-1,A.rep(ok(i)),...
            smallest,order(i,1),order(i,2),rankText(order(i,:)),numel(ok)};
    end
end
M=cell2table(nearest(1:row,:),'VariableNames',{'level','method','selection','scenario','repeat', ...
    'gap','higher_alternative','lower_alternative','ranking','strict_scenarios'});
assert(all(M.scenario>=1 & M.scenario<n));
writetable(M,fullfile(outDir,'review_nearest_score_gaps.csv'));
originalIDs=unique(M.scenario(M.method==methods(1)));
proposedIDs=unique([Q.scenario;M.scenario(M.method==methods(2))]);
review=cell(numel(originalIDs)+numel(proposedIDs),12);
cellRows=cell(36*numel(proposedIDs),10);
details=cell(size(review,1),1);
i=0; j=0;
for m=1:2
    if m==1, cases=originalIDs; else, cases=proposedIDs; end
    for caseID=cases.'
        s=caseID+1;
        x=A.rawInputs(:,:,:,:,:,s);
        x(:,:,:,[1 2 6 7],:)=x(:,:,:,[1 2 6 7],[2 1]);
        values=nan(1,4); dataError=NaN; maxInfo=NaN; validCells=NaN; sameFlags=NaN;
        status="error"; message="";
        frozen=reshape(A.scores(s,m,:),1,4);
        if m==1
            try
                term=spcoca.original_paper_chain(x,A.wt,ones(3,1)/3);
                dataError=max(abs(term-A.term(:,:,:,s)),[],'all');
                cocoso=spcoca.rank_ff_cocoso(term,A.wc,.5);
                values=cocoso.K(:).';
                status=classify(values);
                detail=struct('terminal',term,'scores',values);
            catch err
                message=regexprep(string(err.message),'[\r\n]+',' ');
                detail=struct('error',message);
            end
        else
            [z,info,record]=resolveCases(x,A,s);
            nRows=height(record);
            cellRows(j+1:j+nRows,:)=table2cell(record);
            j=j+nRows;
            validCells=nnz(record.rerun_status=="ok");
            sameFlags=nnz(record.exact_info_match);
            dataError=max(record.max_curve_difference,[],'omitnan');
            maxInfo=max(record.max_numeric_info_difference,[],'omitnan');
            detail=struct('curve',z,'cellInfo',{info},'reviewRows',record);
            if validCells==36
                try
                    [values,dp,dn,ideals]=rankTrajectory(z,A.wt,A.wc);
                    status=classify(values);
                    detail.distance_plus=dp; detail.distance_minus=dn; detail.ideals=ideals;
                catch err
                    message=regexprep(string(err.message),'[\r\n]+',' ');
                end
            else
                message="See review_rerun_cells.csv for failed cell solves";
            end
        end
        sameRank=A.status(s,m)==status && status=="ok" && ...
            scoreRanking(frozen)==scoreRanking(values);
        if m==2 && isfield(detail,'ideals')
            sameRank=sameRank && isequal(detail.ideals,squeeze(A.ideals(s,:,:)));
        end
        scoreError=max(abs(values-frozen));
        i=i+1;
        review(i,:)={caseID,A.lvl(s),methods(m),A.status(s,m),status,sameRank,scoreError,dataError, ...
            maxInfo,validCells,sameFlags,message};
        details{i}=detail;
        fprintf('Review scenario %d %s: %s, match=%d, score max diff %.4g.\n',caseID,methods(m),status,sameRank,scoreError);
    end
end
summary=cell2table(review,'VariableNames',{'scenario','level','method','archived_status', ...
    'rerun_status','same_ranking_and_ideals','max_score_difference','max_terminal_or_curve_difference', ...
    'max_numeric_info_difference','rerun_cells_returned','cells_with_exact_info_match','message'});
cells=cell2table(cellRows(1:j,:),'VariableNames',{'scenario','alternative','criterion', ...
    'rerun_status','exact_info_match','max_curve_difference','max_numeric_info_difference', ...
    'original_main_exitflag','rerun_main_exitflag','message'});
writetable(summary,fullfile(outDir,'review_rerun_summary.csv'),'QuoteStrings','minimal');
writetable(cells,fullfile(outDir,'review_rerun_cells.csv'),'QuoteStrings','minimal');
save(fullfile(outDir,'review_reruns.mat'),'summary','cells','details','M','Q','-v7');
bad=~summary.same_ranking_and_ideals | ~isfinite(summary.max_score_difference) | ...
    summary.max_score_difference>1e-10 | summary.max_terminal_or_curve_difference>1e-9;
badCell=cells.rerun_status~="ok" | ~cells.exact_info_match;
fprintf('REVIEW_RERUN_COMPLETE rows=%d cells=%d decision_differences=%d cell_differences=%d.\n', ...
    height(summary),height(cells),nnz(bad),nnz(badCell));
end

function [Z,info,C]=resolveCases(x,A,s)
Z=nan(3,4,9,2); info=cell(4,9);
rows=cell(36,10); k=0;
for a=1:4
    for c=1:9
        k=k+1;
        prior=A.cellInfo{s,a,c};
        state="error"; equality=false; curveErr=NaN; diffInfo=NaN;
        oldFlag=NaN; newFlag=NaN; message="";
        if ~isempty(prior), oldFlag=prior.main_exitflag; end
        try
            [curve,rec]=solve_cell_paper_data(permute(reshape(x(:,:,a,c,:),3,3,2),[2 1 3]),'pair');
            Z(:,a,c,:)=reshape(curve,3,1,1,2);
            info{a,c}=rec;
            state="ok"; newFlag=rec.main_exitflag;
            if ~isempty(prior)
                equality=isequaln(prior,rec);
                curveErr=max(abs(curve-reshape(A.Z(:,a,c,:,s),3,2)),[],'all');
                compare=@(v)[v.F v.L v.F0 v.L0 v.Fp v.Lp v.t v.rF v.rL ...
                    v.max_triangle_violation v.max_final_epigraph_violation v.main_firstorderopt];
                diffInfo=max([0,abs(compare(rec)-compare(prior))],[],'omitnan');
            end
        catch err
            message=regexprep(string(err.message),'[\r\n]+',' ');
        end
        rows(k,:)={s-1,a,c,state,equality,curveErr,diffInfo,oldFlag,newFlag,message};
    end
end
C=cell2table(rows);
C.Properties.VariableNames={'scenario','alternative','criterion','rerun_status','exact_info_match', ...
    'max_curve_difference','max_numeric_info_difference','original_main_exitflag','rerun_main_exitflag','message'};
end

function [score,dp,dn,ids]=rankTrajectory(Z,wt,wc)
[ip,in]=trajectory_ideal_indices(Z,wt);
ids=[ip;in];
u=Z(:,:,:,1).^3;
v=Z(:,:,:,2).^3;
q=cat(4,u+v/2,sqrt(3)*v/2);
dots=zeros(2,4);
for j=1:2
    ideal=zeros(3,1,9,2);
    for c=1:9
        ideal(:,1,c,:)=q(:,ids(j,c),c,:);
    end
    for a=1:4
        err=reshape(sum((q(:,a,:,:)-ideal).^2,4),3,9);
        dots(j,a)=sqrt(sum((wt*wc.').*err,'all'));
    end
end
dp=dots(1,:); dn=dots(2,:);
assert(all(dp+dn>0));
score=dn./(dp+dn);
end

function r=scoreRanking(x)
[~,order]=sort(x,'descend');
r=rankText(order);
end

function r=rankText(order)
r=strjoin("A"+string(order),">");
end

function s=classify(x)
assert(all(isfinite(x),'all'));
if numel(unique(x))<numel(x), s="tie"; else, s="ok"; end
end

