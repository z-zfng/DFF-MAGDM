function run_temporal_topsis_ablation(repoRoot, outputDir)
% Fixed-input temporal-information ablation; no SPC-OCA reoptimization.
% All numerical outputs are newly computed in MATLAB. No toolbox required.
if nargin < 1 || isempty(repoRoot)
    repoRoot=fileparts(fileparts(fileparts(mfilename('fullpath'))));
end
if nargin < 2 || isempty(outputDir)
    outputDir=fullfile(fileparts(mfilename('fullpath')),'runs', ...
        char(datetime('now','Format','yyyyMMdd_HHmmss')));
end
assert(~isfolder(outputDir) && ~isfile(outputDir),'Use a new output directory.');
source=fullfile(repoRoot,'results','decision');
idealDir=fullfile(repoRoot,'matlab','production');
files=["core_108_nodes.csv";"scenario_weights.csv";"decision_scenarios.csv";"trajectory_ideal_indices.m"];
paths=[string(fullfile(source,files(1:3)));string(fullfile(idealDir,files(4)))];
expected=["cabb01ee2fc5704eed49ad8d9e462713264dc60f"; ...
    "17d7bdafe71e9cd413aa9b31ad4d92ec86a74e5f"; ...
    "caac5231824ee59a92b5a759e4539dab820dc976"; ...
    "3983fcd6d027701c821df1871c16f127ae994a3d"];
sha256=strings(4,1); match=strings(4,1);
for k=1:4
    [sha256(k),match(k)]=check_blob(paths(k),expected(k));
end
mkdir(outputDir);
diary(fullfile(outputDir,'execution.log')); diary on
cleanup=onCleanup(@()diary('off')); %#ok<NASGU>
oldPath=path; restorePath=onCleanup(@()path(oldPath)); %#ok<NASGU>
addpath(idealDir,'-begin');
assert(strcmp(which('trajectory_ideal_indices'),char(paths(4))), ...
    'Unexpected ideal selection helper on MATLAB path; use absolute repoRoot.');
fprintf('MATLAB %s (%s)\n',version,version('-release'));
fprintf('Fixed archive source; no optimization.\n');
disp(ver); tic;
writetable(table(files,expected,sha256,match,'VariableNames', ...
    {'input','expected_git_blob','local_sha256','blob_match'}), ...
    fullfile(outputDir,'input_fingerprints.csv'));
[codeHash,~]=check_blob(string([mfilename('fullpath') '.m']),"");
N=readtable(paths(1),'TextType','string');
W=readtable(paths(2),'TextType','string');
R=readtable(paths(3),'TextType','string');
R=R(R.method=="B_SPCOCA_Trajectory_TOPSIS",:);
n=height(W);
assert(n==12160 && height(R)==n && numel(unique(W.scenario))==n);
assert(W.scenario(1)=="baseline" && sum(W.family=="baseline")==1);
assert(isequal(W.scenario,R.scenario) && isequal(W.family,R.family));
assert(height(N)==108);
Z=nan(3,4,9,2); Qarchive=Z;
for k=1:height(N)
    t=N.period(k); a=N.alternative(k); c=N.criterion(k);
    assert(all([t a c]==fix([t a c])) && t>=1 && t<=3 && ...
        a>=1 && a<=4 && c>=1 && c<=9 && isnan(Z(t,a,c,1)));
    Z(t,a,c,:)=reshape([N.mu(k) N.nu(k)],1,1,1,2);
    Qarchive(t,a,c,:)=reshape([N.q1(k) N.q2(k)],1,1,1,2);
end
assert(all(isfinite(Z(:))) && all(Z(:)>=0) && all(Z(:)<=1+1e-9));
assert(max(sum(Z.^3,4),[],'all')<=1+1e-9);
u=Z(:,:,:,1).^3; v=Z(:,:,:,2).^3;
Q=cat(4,u+v/2,sqrt(3)/2*v);
nodeErr=max(abs(Q-Qarchive),[],'all');
assert(nodeErr<1e-12);
lam=W{:,{'lambda1','lambda2','lambda3'}};
w=W{:,arrayfun(@(j)sprintf('w%d',j),1:9,'UniformOutput',false)};
assert(all(isfinite(lam(:))) && all(isfinite(w(:))) && all(lam(:)>0) && all(w(:)>=0));
assert(max(abs(sum(lam,2)-1))<1e-12 && max(abs(sum(w,2)-1))<1e-12);
ref=R{:,{'score_A1','score_A2','score_A3','score_A4'}};
assert(all(isfinite(ref(:))));
% Dimensions: scenario x alternative x method (1 full, 2 compressed).
V=nan(n,4,2); Dp=V; Dn=V;
varP=nan(n,4); varN=varP; residual=nan(n,4,2);
Ip=nan(n,9); Im=Ip;
status=repmat("OK",n,1); reason=strings(n,1);
for i=1:n
    try
        [ip,im]=trajectory_ideal_indices(Z,lam(i,:));
    catch ME
        if ~strcmp(ME.identifier,'SPCOCA:NonuniqueIdeal'), rethrow(ME); end
        status(i)="NONUNIQUE_IDEAL"; reason(i)=string(ME.message); continue
    end
    Ip(i,:)=ip; Im(i,:)=im;
    sp=zeros(4,2); sm=sp; vp=zeros(4,1); vn=vp;
    for j=1:9
        P=reshape(Q(:,ip(j),j,:),3,2);
        M=reshape(Q(:,im(j),j,:),3,2);
        L=lam(i,:)'; weight=w(i,j);
        for a=1:4
            X=reshape(Q(:,a,j,:),3,2);
            ep=X-P; en=X-M;
            bp=L'*ep; bn=L'*en;
            % The production method sums weighted squared node distances.
            sp(a,1)=sp(a,1)+weight*sum(L.*sum(ep.^2,2));
            sm(a,1)=sm(a,1)+weight*sum(L.*sum(en.^2,2));
            % Same ideals, embedding, weights, and TOPSIS rule; mean trajectories only.
            sp(a,2)=sp(a,2)+weight*sum(bp.^2);
            sm(a,2)=sm(a,2)+weight*sum(bn.^2);
            vp(a)=vp(a)+weight*sum(L.*sum((ep-bp).^2,2));
            vn(a)=vn(a)+weight*sum(L.*sum((en-bn).^2,2));
        end
    end
    assert(all(sp(:)>=0) && all(sm(:)>=0));
    residual(i,:,1)=(sp(:,1)-sp(:,2)-vp)';
    residual(i,:,2)=(sm(:,1)-sm(:,2)-vn)';
    varP(i,:)=vp'; varN(i,:)=vn';
    for m=1:2
        dp=sqrt(sp(:,m)); dn=sqrt(sm(:,m));
        Dp(i,:,m)=dp'; Dn(i,:,m)=dn';
        denom=dp+dn;
        valid=isfinite(denom) & denom>0;
        val=nan(4,1); val(valid)=dn(valid)./denom(valid);
        V(i,:,m)=val';
    end
    if mod(i,1000)==0, fprintf('%d/%d scenarios\n',i,n); end
end
ranking=strings(n,2); winner=ranking; orderStatus=ranking;
near=false(n,2); minGap=nan(n,2);
for i=1:n
    for m=1:2
        [ranking(i,m),winner(i,m),orderStatus(i,m),minGap(i,m)]=rank_scores(V(i,:,m));
        near(i,m)=isfinite(minGap(i,m)) && minGap(i,m)<=1e-10;
    end
end
assert(orderStatus(1,1)=="STRICT",'Full baseline failed.');
sharedBaseline=ranking(1,1); sharedWinner=winner(1,1);
selfTop=false(n,2); selfRank=selfTop; sharedTop=selfTop; sharedRank=selfTop;
for m=1:2
    if strlength(winner(1,m))>0, selfTop(:,m)=winner(:,m)==winner(1,m); end
    if orderStatus(1,m)=="STRICT", selfRank(:,m)=ranking(:,m)==ranking(1,m) & orderStatus(:,m)=="STRICT"; end
    sharedTop(:,m)=winner(:,m)==sharedWinner;
    sharedRank(:,m)=ranking(:,m)==sharedBaseline & orderStatus(:,m)=="STRICT";
end
diffV=abs(V(:,:,1)-ref);
parityScore=max(diffV,[],2); parityRank=ranking(:,1)==R.ranking;
parityRetention=selfTop(:,1)==logical(R.retain_top1) & selfRank(:,1)==logical(R.retain_full_rank);
T=[W table(status,reason,'VariableNames',{'ideal_status','ideal_message'})];
for m=1:2
    prefix=["full","compressed"]; p=char(prefix(m));
    T.([p '_ranking'])=ranking(:,m); T.([p '_winner'])=winner(:,m);
    T.([p '_status'])=orderStatus(:,m); T.([p '_near_tie'])=near(:,m); T.([p '_min_adjacent_gap'])=minGap(:,m);
    T.([p '_self_top1'])=selfTop(:,m); T.([p '_self_full_rank'])=selfRank(:,m);
    T.([p '_shared_top1'])=sharedTop(:,m); T.([p '_shared_full_rank'])=sharedRank(:,m);
    for a=1:4
        T.(sprintf('%s_score_A%d',p,a))=V(:,a,m);
        T.(sprintf('%s_Dplus_A%d',p,a))=Dp(:,a,m);
        T.(sprintf('%s_Dminus_A%d',p,a))=Dn(:,a,m);
    end
end
for a=1:4
    T.(sprintf('omitted_Dplus2_A%d',a))=varP(:,a);
    T.(sprintf('omitted_Dminus2_A%d',a))=varN(:,a);
    T.(sprintf('identity_plus_A%d',a))=residual(:,a,1);
    T.(sprintf('identity_minus_A%d',a))=residual(:,a,2);
end
T.full_archive_max_score_error=parityScore;
T.full_archive_rank_match=parityRank;
T.full_archive_retention_match=parityRetention;
writetable(T,fullfile(outputDir,'paired_scenarios.csv'));
I=table(W.scenario,'VariableNames',{'scenario'});
for j=1:9
    I.(sprintf('positive_c%d',j))=Ip(:,j);
    I.(sprintf('negative_c%d',j))=Im(:,j);
end
writetable(I,fullfile(outputDir,'shared_ideal_indices.csv'));
B=table("A"+string((1:4)'),V(1,:,1)',V(1,:,2)', ...
    Dp(1,:,1)'.^2,Dp(1,:,2)'.^2,varP(1,:)', ...
    Dn(1,:,1)'.^2,Dn(1,:,2)'.^2,varN(1,:)', ...
    'VariableNames',{'alternative','full_score','compressed_score','full_Dplus2', ...
    'compressed_Dplus2','omitted_Dplus2','full_Dminus2','compressed_Dminus2','omitted_Dminus2'});
writetable(B,fullfile(outputDir,'baseline_scores_and_distance_decomposition.csv'));
fam=unique(W.family,'stable'); fam(fam=="baseline")=[];
fam=["ALL_NONBASELINE";fam]; S=table; P=table; G=table;
for k=1:numel(fam)
    mask=W.family==fam(k);
    if k==1,mask=W.family~="baseline";end
    count=sum(mask);
    comparable=mask & orderStatus(:,1)=="STRICT" & orderStatus(:,2)=="STRICT";
    bothUnique=mask & strlength(winner(:,1))>0 & strlength(winner(:,2))>0;
    row=table(fam(k),count,sum(comparable),sum(comparable & ranking(:,1)==ranking(:,2)), ...
        sum(comparable & ranking(:,1)~=ranking(:,2)),sum(bothUnique), ...
        sum(bothUnique & winner(:,1)==winner(:,2)),sum(bothUnique & winner(:,1)~=winner(:,2)), ...
        'VariableNames',{'family','n','both_strict','same_rank','different_rank','both_unique_winner','same_winner','different_winner'});
    G=[G;row]; %#ok<AGROW>
    for m=1:2
        names=["Full trajectory TOPSIS","Time-compressed TOPSIS"];
        row=table(fam(k),names(m),count,ranking(1,m), ...
            sum(selfTop(mask,m)),sum(selfRank(mask,m)), ...
            mean(selfTop(mask,m)),mean(selfRank(mask,m)), ...
            sum(sharedTop(mask,m)),sum(sharedRank(mask,m)), ...
            sum(orderStatus(mask,m)=="TIE"),sum(orderStatus(mask,m)=="UNDEFINED"),sum(near(mask,m)), ...
            'VariableNames',{'family','method','n','baseline_rank','self_top1','self_full_rank', ...
            'self_top1_rate','self_full_rank_rate','shared_top1','shared_full_rank','ties','undefined','near_ties'});
        S=[S;row]; %#ok<AGROW>
    end
    labels=["self_top1","self_full_rank","shared_top1","shared_full_rank"];
    for metric=1:4
        switch metric
            case 1, A=selfTop;
            case 2, A=selfRank;
            case 3, A=sharedTop;
            case 4, A=sharedRank;
        end
        x=A(mask,1); y=A(mask,2);
        row=table(fam(k),labels(metric),count,sum(x&y),sum(x&~y),sum(~x&y),sum(~x&~y), ...
            'VariableNames',{'family','metric','n','both_retain','full_only','compressed_only','neither'});
        P=[P;row]; %#ok<AGROW>
    end
end
writetable(S,fullfile(outputDir,'family_summary.csv'));
writetable(P,fullfile(outputDir,'paired_retention_counts.csv'));
writetable(G,fullfile(outputDir,'ranking_agreement.csv'));
totalResidual=max(abs(residual),[],'all','omitnan');
maxScore=max(parityScore,[],'omitnan');
allPass=all(status=="OK") && all(isfinite(parityScore)) && maxScore<=1e-10 && ...
    all(parityRank) && all(parityRetention) && isfinite(totalResidual) && totalResidual<=1e-12;
A=table(n,nodeErr,maxScore,sum(~parityRank),sum(~parityRetention),totalResidual, ...
    sum(status~="OK"),sum(orderStatus(:,1)~="STRICT"),sum(orderStatus(:,2)=="TIE"), ...
    sum(orderStatus(:,2)=="UNDEFINED"),ranking(1,1),ranking(1,2),allPass, ...
    string(version),string(version('-release')),codeHash,toc, ...
    'VariableNames',{'scenario_count','embedding_error','max_archive_score_error','archive_rank_mismatches', ...
    'archive_retention_mismatches','max_identity_residual','nonunique_ideal_count','full_non_strict_count', ...
    'compressed_tie_count','compressed_undefined_count','full_baseline','compressed_baseline','quality_pass', ...
    'matlab_version','release','code_sha256','elapsed_seconds'});
writetable(A,fullfile(outputDir,'validation_summary.csv'));
save(fullfile(outputDir,'temporal_ablation.mat'),'W','Z','Q','V','Dp','Dn','varP','varN','residual','Ip','Im','T','B','S','P','G','A');
disp(A); disp(S(S.family=="ALL_NONBASELINE",:)); disp(P(P.family=="ALL_NONBASELINE",:));
assert(allPass,'Formal parity or identity validation failed; retain outputs and investigate, do not change model or tolerances.');
end

function [r,w,status,g]=rank_scores(x)
r=""; w=""; g=NaN; status="UNDEFINED";
if any(~isfinite(x)), return; end
[v,idx]=sort(x,'descend');
g=min(abs(diff(v))); status="STRICT";
if g==0, status="TIE"; end
if v(1)>v(2), w="A"+string(idx(1)); end
starts=[1 find(diff(v)~=0)+1]; ends=[starts(2:end)-1 numel(v)];
parts=strings(1,numel(starts));
for h=1:numel(starts)
    % Sorting IDs within a tied set is only display order, not tie breaking.
    parts(h)=strjoin("A"+string(sort(idx(starts(h):ends(h)))),"=");
end
r=strjoin(parts,">");
end

function [sha256,match]=check_blob(p,expected)
fid=fopen(p,'rb'); assert(fid>=0,'Missing file: %s',p);
closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
b=fread(fid,inf,'*uint8'); sha256=digest(b,'SHA-256'); match="raw";
if strlength(expected)==0,return;end
if gitblob(b)==expected,return;end
% Windows checkout may translate LF to CRLF. Accept only exact Git blob
% identity after line-ending conversion, never numerical changes.
s=char(b'); lf=strrep(s,sprintf('\r\n'),sprintf('\n'));
if gitblob(uint8(lf(:)))==expected,match="LF-normalized";return;end
crlf=strrep(lf,sprintf('\n'),sprintf('\r\n'));
if gitblob(uint8(crlf(:)))==expected,match="CRLF-normalized";return;end
error('Input Git blob mismatch: %s',p);
end

function h=gitblob(b)
header=uint8(sprintf('blob %d%c',numel(b),0));
h=digest([header(:);b(:)],'SHA-1');
end
function h=digest(b,alg)
md=java.security.MessageDigest.getInstance(alg);
md.update(typecast(uint8(b(:)),'int8'));
h=string(lower(reshape(dec2hex(typecast(md.digest,'uint8'),2).',1,[])));
end
