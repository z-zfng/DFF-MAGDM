function verify_input_perturbation_formal(repo,outDir)
% Independent read-only numerical checks. Repeat 1 at each level use the frozen solver.
assert(strcmp(version('-release'),'2023b'),'Run with MATLAB R2023b.');
prod=fullfile(repo,'matlab','production');
core=fullfile(repo,'matlab','core');
addpath(core,'-begin'); addpath(prod,'-begin');
assert(strcmp(which('solve_cell_paper_data'),fullfile(prod,'solve_cell_paper_data.m')));
diary(fullfile(outDir,'audit_run.log')); diaryCleanup=onCleanup(@()diary('off')); %#ok<NASGU>
assert(isfile(fullfile(outDir,'formal_arrays.mat')),'The full formal batch must finish first.');
A=load(fullfile(outDir,'formal_arrays.mat'));
manifest=jsondecode(fileread(fullfile(outDir,'run_manifest.json')));
assert(manifest.seed==20261206 && manifest.repeats_per_level==100 && manifest.planned_nonbaseline==300 && manifest.fixed_weights && manifest.core_reoptimized);
B=load(fullfile(outDir,'design_inputs.mat'));
src=fullfile(repo,'data','input','data','smartgrid_2025_source_frozen.mat');
D=load(src);
codes=readtable(fullfile(outDir,'code_SHA256.csv'),'TextType','string','ReadVariableNames',true,'Delimiter',',');
for i=1:height(codes)
        localPath=which(char(codes.file(i)));
    if isempty(localPath)
        localPath=which("spcoca."+erase(codes.file(i),".m"));
    end
    assert(~isempty(localPath) && strcmp(paper_sha256(localPath),codes.sha256(i)), ...
        'Code fingerprint mismatch: %s',codes.file(i));
end
expected='5e8019a1901347bc67809bc0f25f873933a40207a55724f86bc7b691fcbeb32d';
assert(strcmp(paper_sha256(src),expected) && strcmp(A.sourceSHA,expected));
assert(isequal(A.rawInputs,B.rawInputs) && isequal(A.noise,B.noise));
assert(isequal(A.wt,D.time_weights(:),B.wt) && isequal(A.wc,D.criterion_weights(:),B.wc));
assert(isequal(size(A.rawInputs),[3 3 4 9 2 301]) && isequal(A.radii,[.05 .10 .20]));
assert(isequal(A.lvl,[0;repelem((1:3).',100)]) && isequal(A.rep,[0;repmat((1:100).',3,1)]));
assert(isequal(A.rawInputs(:,:,:,:,:,1),D.raw_t_e_a_c_2));
rng(20261206,'twister');
angles=2*pi*rand(324,100); lengths=sqrt(rand(324,100));
assert(isequal(A.noise,cat(3,lengths.*cos(angles),lengths.*sin(angles))));
assert(isequal(canonical(D.raw_t_e_a_c_2),D.normalized_t_e_a_c_2));
fprintf('Input hash, design, weights, baseline and frozen normalization verified.\n');

T=readtable(fullfile(outDir,'scenario_design.csv'));
R=readtable(fullfile(outDir,'scenario_results.csv'),'TextType','string');
C=readtable(fullfile(outDir,'cell_diagnostics.csv'),'TextType','string');
assert(height(T)==301 && height(R)==602 && height(C)==10836);
assert(isequal(T.scenario,(0:300).') && isequal(T.level,A.lvl) && isequal(T.repeat,A.rep));
assert(height(unique(R(:,{'scenario','method'})))==602);
assert(height(unique(C(:,{'scenario','alternative','criterion'})))==10836);
assert(isequal(sortrows(C(:,1:3)),C(:,1:3)));
methods=["Dynamic_FF_CoCoSo" "SPC_OCA_Trajectory_TOPSIS"];
issues=strings(0,1);
numbers=zeros(1,11);
% proposal, displacement stats, raw legal, term, CoCoSo, TOPSIS, distances,
% cell F/L/endpoints, fitted regret, re-optimization curves, re-optimization diagnostics.
reStatus=repmat("unverified",301,2); verifiedScores=nan(301,2,4);
top=nan(301,2); fullRank=top; kendall=top;
stages=["process_lift" "main" "final_lift"];
stops=cell(10836*3,12);
iStop=0; degenerate=0; missingCell=0;
base=chart(reshape(D.raw_t_e_a_c_2,[],2));
for s=1:301
    raw=A.rawInputs(:,:,:,:,:,s);
    q=chart(reshape(raw,[],2));
    numbers(3)=max(numbers(3),ffnViolation(reshape(raw,[],2)));
    X=canonical(raw);
    counts=0; rad=0;
    if s>1
        rad=A.radii(A.lvl(s)); prop=base+rad*squeeze(A.noise(:,A.rep(s),:));
        [expectedQ,counts]=projectTriangle(prop);
        numbers(1)=max(numbers(1),max(abs(q-expectedQ),[],'all'));
    end
    delta=vecnorm(q-base,2,2);
    data=[sqrt(mean(delta.^2)),mean(delta),max(delta)];
    numbers(2)=max(numbers(2),max(abs(data-[T.input_q_rms(s),T.input_q_mean(s),T.input_q_max(s)])));
    assert(T.projected_nodes(s)==counts && T.radius(s)==rad && max(delta)<=rad+1e-10);

    try
        term=independentTerminal(X,A.wt);
        score=independentCoCoSo(term,A.wc);
        reStatus(s,1)=decisionStatus(score);
        if all(isfinite(A.term(:,:,:,s)),'all')
            numbers(4)=max(numbers(4),max(abs(A.term(:,:,:,s)-term),[],'all'));
            numbers(5)=max(numbers(5),max(abs(A.scores(s,1,:)-reshape(score,1,1,4)),[],'all'));
        end
        verifiedScores(s,1,:)=score;
    catch err
        fprintf(2,'Independent CoCoSo error scenario %d: %s\n',s-1,err.message);
        reStatus(s,1)="error";
        issues(end+1)="CoCoSo audit scenario "+(s-1)+": "+string(err.message); %#ok<AGROW>
    end

    valid=true;
    for a=1:4
        for c=1:9
            k=(s-1)*36+(a-1)*9+c;
            assert(C.scenario(k)==s-1 && C.alternative(k)==a && C.criterion(k)==c);
            info=A.cellInfo{s,a,c};
            if isempty(info)
                valid=false; missingCell=missingCell+1;
                assert(strlength(A.cellError(s,a,c))>0 && ~ismissing(C.error(k)));
                continue;
            end
            degenerate=degenerate+strcmp(info.flag,'DEGENERATE');
            E=reshape(X(:,:,a,c,:),3,3,2);
            P=reshape(A.Z(:,a,c,:,s),3,2);
            assert(ffnViolation(P)<=1e-7 && string(info.flag)==C.flag(k));
            assert(string(info.labels)==A.labels(s,a,c));
            assert(max(abs([C.F(k) C.L(k) C.t(k)]-[info.F info.L info.t]))<1e-12);
            [errObj,errReg]=auditCell(E,P,info);
            numbers(8)=max(numbers(8),errObj);
            numbers(9)=max(numbers(9),errReg);
            for h=1:numel(stages)
                qstage=stages(h);
                exit=info.(qstage+"_exitflag"); opt=info.(qstage+"_firstorderopt");
                if isnan(exit), class="not_applicable";
                elseif exit<=0, class="nonpositive_exit";
                elseif exit==2, class="step_stop";
                else, class="other_positive_exit";
                end
                iStop=iStop+1;
                stops(iStop,:)={s-1,A.lvl(s),a,c,qstage,string(info.flag),exit,opt,class, ...
                    info.max_triangle_violation,info.max_final_epigraph_violation, ...
                    info.(qstage+"_message")};
            end
        end
    end
    if valid
        try
            [score,dp,dn,ideal]=independentTopsis(A.Z(:,:,:,:,s),A.wt,A.wc);
            verifiedScores(s,2,:)=score;
            reStatus(s,2)=decisionStatus(score);
            numbers(6)=max(numbers(6),max(abs(A.scores(s,2,:)-reshape(score,1,1,4)),[],'all'));
            numbers(7)=max(numbers(7),max(abs([dp-A.Dp(s,:),dn-A.Dn(s,:)])));
            assert(isequal(ideal,squeeze(A.ideals(s,:,:))));
        catch err
            fprintf(2,'Independent TOPSIS error scenario %d: %s\n',s-1,err.message);
            reStatus(s,2)="error";
            issues(end+1)="TOPSIS audit scenario "+(s-1)+": "+string(err.message); %#ok<AGROW>
        end
    else
        reStatus(s,2)="error";
        issues(end+1)="SPC-OCA source cell solve failed, scenario "+(s-1); %#ok<AGROW>
    end
    for h=1:2
        row=R(R.scenario==s-1 & R.method==methods(h),:);
        assert(height(row)==1 && row.status==A.status(s,h));
        if reStatus(s,h)~=A.status(s,h)
            issues(end+1)="Rank availability differs, scenario "+(s-1)+" "+methods(h); %#ok<AGROW>
        end
        if A.status(s,h)=="ok" && reStatus(s,h)=="ok"
            v=reshape(verifiedScores(s,h,:),1,4);
            [sorted,order]=sort(v,'descend');
            [top(s,h),fullRank(s,h),kendall(s,h)]=retention(order);
            assert(row.ranking==strjoin("A"+string(order),">") && row.winner=="A"+string(order(1)));
            assert(max(abs([row.score_A1 row.score_A2 row.score_A3 row.score_A4]-v))<1e-10);
            assert(max(abs([row.retain_top1 row.retain_full_rank row.kendall_tau row.top_gap row.A4_minus_A3] ...
                -[top(s,h) fullRank(s,h) kendall(s,h) sorted(1)-sorted(2) v(4)-v(3)]))<1e-10);
        elseif A.status(s,h)~="ok"
            assert(isnan(row.retain_top1) && isnan(row.retain_full_rank));
        end
    end
end
stops=cell2table(stops(1:iStop,:),'VariableNames',{'scenario','level','alternative','criterion', ...
    'stage','cell_flag','exitflag','firstorderopt','stop_class','triangle_violation','final_epigraph_violation','message'});
writetable(stops,fullfile(outDir,'audit_stage_diagnostics.csv'),'QuoteStrings','minimal');
stopSummary=groupsummary(stops,{'level','stage','stop_class'});
writetable(stopSummary,fullfile(outDir,'audit_stage_summary.csv'));
epi=stops.final_epigraph_violation;
maxEpi=max([0;epi(isfinite(epi))]);
maxTriangle=max([0;stops.triangle_violation]);
if maxTriangle>5e-8 || maxEpi>2e-4
    issues(end+1)="Observed feasibility residual exceeds an existing solver bound";
end
assert(isequaln(top,A.ret1) && isequaln(fullRank,A.retfull) && max(abs(kendall-A.tau),[],'all','omitnan')<1e-12);
assert(all(numbers(1:8)<[1e-13 1e-13 1e-10 1e-12 1e-10 1e-10 1e-10 1e-7]));
assert(numbers(9)<2e-4);
[level,pair]=verifySummaries(outDir,A,methods,top,fullRank,kendall);
trajectoryCheck(outDir,A);
solverRankingDiagnostics(outDir,A);
fprintf('All scenario inputs, returned cell objectives, ranking data and tables verified.\n');
[recheck,redoIssues]=reoptimizeFirst(A,outDir);
issues=[issues;redoIssues];
numbers(10)=max(recheck.max_curve_difference,[],'omitnan');
numbers(11)=max(recheck.max_numeric_info_difference,[],'omitnan');
writelines(["Audit issue records: "+numel(issues);issues],fullfile(outDir,'audit_issues.txt'));
writeReport(outDir,numbers,stops,missingCell,degenerate,level,pair,recheck,issues,maxEpi,maxTriangle);
fprintf('FORMAL_INPUT_AUDIT_COMPLETE: %d unresolved/reproduced issue records. Consult AUDIT.md for scope and status.\n',numel(issues));
end

function x=canonical(raw)
x=raw;
for c=[1 2 6 7]
    x(:,:,:,c,1)=raw(:,:,:,c,2);
    x(:,:,:,c,2)=raw(:,:,:,c,1);
end
end

function q=chart(ff)
c=ff.^3;
q=c*[1 0;.5 sqrt(3)/2];
end

function v=ffnViolation(ff)
assert(all(isfinite(ff),'all'));
v=max([0;-ff(:);ff(:)-1;sum(ff.^3,2)-1]);
end

function [q,n]=projectTriangle(proposal)
% Independent vector construction: test three halfspaces and all edge candidates.
vertices=[0 0;1 0;.5 sqrt(3)/2];
u=proposal(:,1)-proposal(:,2)/sqrt(3);
v=2*proposal(:,2)/sqrt(3);
outside=u<0 | v<0 | sum([u v],2)>1;
n=nnz(outside); q=proposal;
bad=proposal(outside,:);
if isempty(bad),return;end
candidates=zeros(n,2,3); cost=zeros(n,3);
for j=1:3
    a=vertices(j,:); direction=vertices(mod(j,3)+1,:)-a;
    t=max(0,min(1,(bad-a)*direction.'/sum(direction.^2)));
    candidates(:,:,j)=a+t.*direction;
    cost(:,j)=sum((candidates(:,:,j)-bad).^2,2);
end
[~,choice]=min(cost,[],2);
for j=1:3
    ids=find(outside);
    q(ids(choice==j),:)=candidates(choice==j,:,j);
end
end

function T=independentTerminal(X,time)
% Scalar use of DFFSSWA power means and subsequent equally weighted FFWA.
T=zeros(4,9,2);
for a=1:4
    for c=1:9
        u=zeros(3,1); v=u;
        for e=1:3
            ff=reshape(X(:,e,a,c,:),3,2).^3;
            u(e)=1-powerMinus2(1-ff(:,1),time);
            v(e)=powerMinus2(ff(:,2),time);
        end
        T(a,c,:)=[nthroot(1-prod(nthroot(1-u,3)),3),nthroot(prod(nthroot(v,3)),3)];
    end
end
assert(ffnViolation(reshape(T,[],2))<1e-10);
end

function v=powerMinus2(x,time)
if any(x<=0),v=0;else,v=sqrt(1/sum(time./(x.^2)));end
end

function s=independentCoCoSo(ff,w)
accuracy=(1+ff(:,:,1).^3-ff(:,:,2).^3)/2;
w=w(:)'/sum(w);
one=sum(accuracy.*w,2); two=sum(accuracy.^w,2);
assert(all(one>0 & two>0));
strategies=[(one+two)/sum(one+two),one/min(one)+two/min(two),(one+two)/(max(one)+max(two))];
s=(nthroot(prod(strategies,2),3)+mean(strategies,2)).';
end

function [b,dp,dn,ids]=independentTopsis(Z,wt,wc)
u=Z(:,:,:,1).^3; v=Z(:,:,:,2).^3;
ws=squeeze(sum(wt.*((1+u-v)/2),1));
wh=squeeze(sum(wt.*(u+v),1));
ids=zeros(2,9);
for c=1:9
    for side=1:2
        direction=3-2*side;
        keys=direction*[ws(:,c) wh(:,c)];
        [ordered,ix]=sortrows(keys,[-1 -2]);
        top=find(all(ordered==ordered(1,:),2));
        for k=2:numel(top)
            j=top(k);
            assert(isequal(Z(:,ix(1),c,:),Z(:,ix(j),c,:)),'Nonunique ideal in independent audit');
        end
        % Equal paths have identical geometry. The production index is the first.
        ids(side,c)=min(ix(top));
    end
end
% Geometric squared distance is (delta u)^2+(delta u)(delta v)+(delta v)^2.
d=zeros(2,4);
weights=wt*wc.';
for h=1:2
    for a=1:4
        ix=sub2ind([4 9],ids(h,:),1:9);
        ur=reshape(u,3,36); vr=reshape(v,3,36);
        du=reshape(u(:,a,:),3,9)-ur(:,ix);
        dv=reshape(v(:,a,:),3,9)-vr(:,ix);
        d(h,a)=sqrt(sum(weights.*(du.^2+du.*dv+dv.^2),'all'));
    end
end
dp=d(1,:); dn=d(2,:);
assert(all(dp+dn>0));
b=dn./(dp+dn);
end

function status=decisionStatus(s)
assert(all(isfinite(s)));
if numel(unique(s))==4, status="ok"; else, status="tie"; end
end

function [top,complete,tau]=retention(order)
top=order(1)==4; complete=isequal(order,[4 3 1 2]);
[~,places]=ismember([4 3 1 2],order);
pairs=nchoosek(1:4,2);
tau=mean(sign(places(pairs(:,2))-places(pairs(:,1))));
end

function [objectiveError,regretError]=auditCell(E,P,info)
Q=reshape(chart(reshape(E,9,2)),3,3,2);
q=chart(P);
comb=[1 2;1 3;2 3]; distance=zeros(3,1);
for j=1:3
    distance(j)=sum((Q(:,comb(j,1),:)-Q(:,comb(j,2),:)).^2,'all');
end
labs=double(char(info.labels))-double('0');
assert(nnz(labs==0)==2 && nnz(labs==1)==1);
assert(sum((Q(:,find(labs==0,1,'first'),:)-Q(:,find(labs==0,1,'last'),:)).^2,'all') <= min(distance)+1e-13);
changes=diff(Q,1,1);
base0=reshape(mean(changes(:,labs==0,:),2),2,2);
base1=reshape(changes(:,labs==1,:),2,2);
loss=@(x)max(sum((diff(x)-base0).^2,'all')/3,sum((diff(x)-base1).^2,'all')/6);
state=@(x)mean(sqrt(sum((Q-reshape(x,3,1,2)).^2,[1 3])/3));
q0=chart(info.state_endpoint_ffn); qp=chart(info.process_endpoint_ffn);
dp=(sqrt(2)*base0+base1)/(sqrt(2)+1);
objectiveError=max(abs([state(q),loss(q),state(q0),loss(q0),state(qp),loss(qp),reshape(diff(qp)-dp,1,[])] ...
    -[info.F info.L info.F0 info.L0 info.Fp info.Lp zeros(1,4)]));
regretError=0;
if strcmp(info.flag,'NORMAL')
    df=info.Fp-info.F0; dl=info.L0-info.Lp;
    assert(df>1e-10 && dl>1e-10);
    % Recompute epigraph constraints in original loss units before division.
    regretError=max(abs([info.F-info.F0-df*info.t,info.L-info.Lp-dl*info.t]./[df dl]));
else
    assert(strcmp(info.flag,'DEGENERATE') && (info.Fp-info.F0<=1e-10 || info.L0-info.Lp<=1e-10));
end
end



function [level,pair]=verifySummaries(out,A,methods,top,full,kendall)
L=readtable(fullfile(out,'level_summary.csv'),'TextType','string');
P=readtable(fullfile(out,'paired_summary.csv'));
assert(height(L)==6 && height(P)==3);
records=zeros(6,14); paired=zeros(3,12);
rowNames=strings(6,1);
for l=1:3
    selected=A.lvl==l;
    n=nnz(selected);
    for m=1:2
        ok=selected & A.status(:,m)=="ok";
        nOk=nnz(ok); t=nnz(selected & A.status(:,m)=="tie"); f=nnz(selected & A.status(:,m)=="error");
        p=sum(top(ok,m)); q=sum(full(ok,m));
        assert(nOk+t+f==n);
        baseline=L(L.level==l & L.method==methods(m),:);
        assert(height(baseline)==1);
        hist=[n nOk t f p q mean(kendall(ok,m))];
        assert(isequaln(round(hist,13),round(baseline{1,4:end},13)));
        i=(l-1)*2+m;
        records(i,:)=[l A.radii(l) n nOk t f p q p/nOk q/nOk p/n (p+n-nOk)/n q/n (q+n-nOk)/n];
        rowNames(i)=methods(m);
    end
    ok=selected & all(A.status=="ok",2);
    u=top(ok,:); v=full(ok,:);
    paired(l,:)=[l A.radii(l) n nnz(ok) ...
        nnz(all(u==1,2)) nnz(u(:,2)>u(:,1)) nnz(u(:,1)>u(:,2)) nnz(all(u==0,2)) ...
        nnz(all(v==1,2)) nnz(v(:,2)>v(:,1)) nnz(v(:,1)>v(:,2)) nnz(all(v==0,2))];
    assert(isequal(P{P.level==l,:},paired(l,1:11)));
end
level=array2table(records,'VariableNames',{'level','radius','planned','strict_valid','tied','failed','retained_top1', ...
    'retained_full','top1_rate_strict','full_rate_strict','top1_lower_planned','top1_upper_planned', ...
    'full_lower_planned','full_upper_planned'});
level.method=rowNames;
level=movevars(level,'method','After','radius');
pair=array2table(paired,'VariableNames',[P.Properties.VariableNames {'full_neither'}]);
writetable(level,fullfile(out,'audit_retention_rates.csv'));
writetable(pair,fullfile(out,'audit_paired_reconstruction.csv'));
end

function trajectoryCheck(out,A)
T=readtable(fullfile(out,'trajectory_changes.csv'));
assert(height(T)==301 && isequal(T.scenario,(0:300).'));
base=chart(reshape(A.Z(:,:,:,:,1),[],2));
for s=1:301
    if all(isfinite(A.Z(:,:,:,:,s)),'all')
        z=chart(reshape(A.Z(:,:,:,:,s),[],2));
        d=sqrt(mean(sum((z-base).^2,2)));
        g=nnz(A.labels(s,:,:)~=A.labels(1,:,:))/36;
        assert(abs(T.collective_q_rms(s)-d)<1e-13 && abs(T.group_change_fraction(s)-g)<1e-13);
    else
        assert(isnan(T.collective_q_rms(s)) && isnan(T.group_change_fraction(s)));
    end
end
end

function [summ,issues]=reoptimizeFirst(A,out)
pv=[2 102 202]; issues=strings(0,1);
rows=cell(108,12); summaries=cell(3,10); idx=0;
for j=1:3
    s=pv(j);
    X=canonical(A.rawInputs(:,:,:,:,:,s));
    fresh=nan(3,4,9,2);
    for a=1:4
        for c=1:9
            idx=idx+1;
            comparison="verified"; textMessage="";
            curveErr=NaN; statErr=NaN; flagsMatch=false; groupMatch=false;
            firstErr=NaN; stopMessageMatch=false;
            prior=A.cellInfo{s,a,c};
            try
                [z,info]=solve_cell_paper_data(permute(reshape(X(:,:,a,c,:),3,3,2),[2 1 3]),'pair');
                fresh(:,a,c,:)=reshape(z,3,1,1,2);
                if isempty(prior)
                    comparison="original_failed_rerun_succeeded";
                else
                    curveErr=max(abs(z-reshape(A.Z(:,a,c,:,s),3,2)),[],'all');
                    statErr=max(abs(numericValues(info)-numericValues(prior)));
                    keys={'process_lift_exitflag','main_exitflag','final_lift_exitflag','main_attempts'};
                    flagsMatch=isequaln(takeFields(info,keys),takeFields(prior,keys));
                    groupMatch=strcmp(info.labels,prior.labels) && strcmp(info.flag,prior.flag);
                    opts={'process_lift_firstorderopt','main_firstorderopt','final_lift_firstorderopt'};
                    f1=cell2mat(takeFields(info,opts)); f2=cell2mat(takeFields(prior,opts));
                    assert(isequal(isnan(f1),isnan(f2)));
                    firstErr=max([0,abs(f1(isfinite(f1))-f2(isfinite(f2)))]);
                    states={'process_lift_message','main_message','final_lift_message'};
                    stopMessageMatch=isequal(takeFields(info,states),takeFields(prior,states));
                    if curveErr>1e-9 || statErr>1e-9 || firstErr>1e-9 || ~all([flagsMatch groupMatch stopMessageMatch])
                        comparison="numeric_or_diagnostic_difference";
                    end
                end
            catch err
                textMessage=string(err.message);
                if isempty(prior), comparison="reproduced_failure"; else, comparison="rerun_failed"; end
            end
            if comparison~="verified"
                issues(end+1)="Rerun scenario "+(s-1)+", A"+a+" C"+c+": "+comparison+" "+textMessage; %#ok<AGROW>
            end
            rows(idx,:)={s-1,j,a,c,comparison,curveErr,statErr,firstErr,flagsMatch,groupMatch, ...
                stopMessageMatch,regexprep(textMessage,'[\r\n]+',' ')};
        end
    end
    sameRanking=false; scoreError=NaN; sameIdeals=false; stopCode="error";
    try
        [v,dp,dn,ideals]=independentTopsis(fresh,A.wt,A.wc);
        stopCode=decisionStatus(v);
        origin=reshape(A.scores(s,2,:),1,4);
        [~,r1]=sort(v,'descend'); [~,r2]=sort(origin,'descend');
        sameRanking=isequal(r1,r2) && stopCode==A.status(s,2);
        scoreError=max(abs(v-origin));
        sameIdeals=isequal(ideals,squeeze(A.ideals(s,:,:)));
        if ~sameRanking || ~sameIdeals || scoreError>1e-9 || max(abs([dp-A.Dp(s,:),dn-A.Dn(s,:)]))>1e-9
            issues(end+1)="Rerun decision differs: scenario "+(s-1); %#ok<AGROW>
        end
    catch err
        issues(end+1)="Rerun decision unavailable: scenario "+(s-1)+" "+string(err.message); %#ok<AGROW>
    end
    block=rows((idx-35):idx,:);
    summaries(j,:)={s-1,j,36,nnz(string(block(:,5))=="verified"),max(cell2mat(block(:,6)),[],'omitnan'), ...
        max(cell2mat(block(:,7)),[],'omitnan'),scoreError,sameRanking,sameIdeals,stopCode};
    fprintf('Repeat=1 rerun finished, scenario %d: %s.\n',s-1,stopCode);
end
writetable(cell2table(rows,'VariableNames',{'scenario','level','alternative','criterion','comparison','curve_diff', ...
    'numeric_info_diff','firstorder_diff','flags_match','groups_match','messages_match','message'}), ...
    fullfile(out,'audit_repeat1_cells.csv'),'QuoteStrings','minimal');
summ=cell2table(summaries,'VariableNames',{'scenario','level','attempted_cells','verified_cells','max_curve_difference', ...
    'max_numeric_info_difference','score_difference','same_ranking','same_ideals','status'});
writetable(summ,fullfile(out,'audit_repeat1_summary.csv'));
end

function c=takeFields(info,keys)
c=cellfun(@(x)info.(x),keys,'UniformOutput',false);
end

function v=numericValues(info)
v=[info.F info.L info.F0 info.L0 info.Fp info.Lp info.t info.rF info.rL info.max_triangle_violation info.max_ffn_violation];
end

function writeReport(out,err,stops,missing,degenerate,level,pair,recheck,issues,maxEpi,maxTriangle)
p=fullfile(out,'AUDIT.md');
f=fopen(p,'w','n','UTF-8');
assert(f>=0); closeFile=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'# Smart Grid raw FFN perturbation formal batch audit\n\nMATLAB %s. See run_manifest.json for the exact execution revision.\n\n',version);
fprintf(f,'The audit recomputed disk projection, the cost-benefit transform, Dynamic FF-CoCoSo and complete-trajectory TOPSIS from the saved matrices. It checked both reference and final cell objectives, admissibility, exact ordering, retention and all paired counts. It independently reran the frozen 36-cell solver for repeat 1 at each of the three predeclared levels.\n\n');
fprintf(f,'- Worst input projection residual %.4g and displacement-statistic residual %.4g.\n',err(1:2));
fprintf(f,'- Worst raw FFN domain violation %.4g. Recomputed terminal FFN and CoCoSo-score deviations %.4g and %.4g.\n',err(3:5));
fprintf(f,'- Independent TOPSIS score and distance deviations %.4g and %.4g. Ideal-trajectory identifications match.\n',err(6:7));
fprintf(f,'- Cell and endpoint objective residual %.4g. Worst absolute normalized-regret balance residual %.4g.\n',err(8:9));
fprintf(f,'- Maximum available triangle residual %.4g and final epigraph residual %.4g. Rerun curve and numeric diagnostics max deviations %.4g and %.4g.\n',maxTriangle,maxEpi,err(10:11));
fprintf(f,'- Missing returned cell solutions: %d. Mathematically degenerate reference cells: %d. Audit issue records: %d.\n\n',missing,degenerate,numel(issues));

fprintf(f,'## Strict retention\n\n');
fprintf(f,'| Radius | Method | Planned | Strict | Ties | Failed | Top preserved | Full preserved | Top rate | Full rate |\n');
fprintf(f,'|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for j=1:height(level)
    q=level(j,:);
    fprintf(f,'| %.2f | %s | %d | %d | %d | %d | %d | %d | %.2f%% | %.2f%% |\n', ...
        q.radius,q.method,q.planned,q.strict_valid,q.tied,q.failed,q.retained_top1,q.retained_full,100*q.top1_rate_strict,100*q.full_rate_strict);
end
fprintf(f,'\nRates divide by the strict denominator. When not all planned scenarios are strict, the unresolved outcomes remain in the planned-denominator lower and upper bounds in audit_retention_rates.csv. The strict pair counts are %s. These are finite independent formal-batch counts under the specified disk design.\n\n',mat2str(pair.paired_strict_valid.'));
fprintf(f,'## Solver stops and replication\n\n');
fprintf(f,'| Stage | Flag | Count | Maximum recorded first-order metric |\n|---|---:|---:|---:|\n');
for stage=["process_lift" "main" "final_lift"]
    observed=stops(stops.stage==stage,:);
    flags=unique(observed.exitflag);
    for j=1:numel(flags)
        flag=flags(j);
        if isnan(flag), take=isnan(observed.exitflag); else, take=observed.exitflag==flag; end
        opt=observed.firstorderopt(take);
        fprintf(f,'| %s | %g | %d | %.6g |\n',stage,flag,nnz(take),max([NaN;opt],[],'omitnan'));
    end
end
fprintf(f,'\nExitflag 2 is the solver''s step-size stop, not a first-order or global optimality certificate. For per-stage solver messages and residuals see audit_stage_diagnostics.csv. Baseline agreement with the official score archive is in baseline_archive_check.csv.\n\n');
fprintf(f,'Preselected rerun verified %d of %d cells, with matching TOPSIS strict ranking on %d of 3 repeats. See audit_repeat1_summary.csv and audit_repeat1_cells.csv.\n\n', ...
    sum(recheck.verified_cells),sum(recheck.attempted_cells),nnz(recheck.same_ranking));
if isempty(issues)
    fprintf(f,'Audit status: all specified numerical checks agree for the observed outputs. Solver stop classes are reported separately.\n');
else
    fprintf(f,'Audit status: inspect the retained discrepancies in audit_issues.txt before interpreting affected scenarios.\n');
end
end



function solverRankingDiagnostics(out,A)
% Read-only diagnostics: a first-order optimality metric and a score
% difference have distinct units. Do not compare them as an error bound.
n=numel(A.lvl); maxFirst=nan(n,1); countStep=zeros(n,1);
countNonpositive=zeros(n,1); missing=zeros(n,1); topGap=nan(n,1); adjacentGap=nan(n,1);
for s=1:n
    for a=1:4,for c=1:9
        i=A.cellInfo{s,a,c};
        if isempty(i),missing(s)=missing(s)+1;continue;end
        f=i.main_exitflag;
        countStep(s)=countStep(s)+(f==2);
        countNonpositive(s)=countNonpositive(s)+(isfinite(f)&&f<=0);
        t=i.main_firstorderopt;
        if isfinite(t),maxFirst(s)=max([maxFirst(s),t],[],'omitnan');end
    end,end
    if A.status(s,2)=="ok"
        z=sort(reshape(A.scores(s,2,:),1,4),'descend');
        gaps=-diff(z);topGap(s)=gaps(1);adjacentGap(s)=min(gaps);
    end
end
T=table((0:n-1)',A.lvl,A.rep,countStep,countNonpositive,missing,maxFirst,topGap,adjacentGap, ...
    'VariableNames',{'scenario','level','repeat','main_step_stops','main_nonpositive_stops','missing_cells','max_main_firstorderopt','topsis_top_gap','topsis_min_adjacent_gap'});
writetable(T,fullfile(out,'solver_ranking_diagnostics.csv'));
% Identify the worst first-order record and smallest adjacent score gap
% within each level. Retain diagnostics; never discard these scenarios.
rows=cell(0,4);
for l=1:3
    ids=find(T.level==l & isfinite(T.max_main_firstorderopt));
    if ~isempty(ids)
        [val,j]=max(T.max_main_firstorderopt(ids));
        rows(end+1,:)={l,"largest_main_firstorderopt",T.scenario(ids(j)),val}; %#ok<AGROW>
    end
    ids=find(T.level==l & isfinite(T.topsis_min_adjacent_gap));
    if ~isempty(ids)
        [val,j]=min(T.topsis_min_adjacent_gap(ids));
        rows(end+1,:)={l,"smallest_topsis_adjacent_gap",T.scenario(ids(j)),val}; %#ok<AGROW>
    end
end
writetable(cell2table(rows,'VariableNames',{'level','diagnostic','scenario','value'}),fullfile(out,'solver_ranking_review_cases.csv'));
end
