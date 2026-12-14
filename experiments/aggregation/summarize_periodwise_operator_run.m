function summarize_periodwise_operator_run()
% Summarize only the verified MATLAB results. No operator or model is run here.
root=fileparts(mfilename('fullpath'));
out=fullfile(root,'outputs_MATLAB');
summary=readtable(fullfile(out,'all_method_summary.csv'),'TextType','string');
cells=readtable(fullfile(out,'all_cell_metrics.csv'),'TextType','string');
main=readtable(fullfile(out,'external_comparison.csv'),'TextType','string');
sens=readtable(fullfile(out,'parameter_sensitivity_summary.csv'),'TextType','string');
official=readtable(fullfile(out,'paired_cell_comparison.csv'),'TextType','string');
assert(height(summary)==18 && height(cells)==648 && height(main)==10 && height(sens)==5);
assert(height(readtable(fullfile(out,'all_trajectory_nodes.csv')))==1944);
assert(height(readtable(fullfile(out,'all_group_metrics.csv')))==1296);
assert(contains(fileread(fullfile(out,'MATLAB_audit.txt')),'PERIODWISE_OPERATORS_MATLAB_PASS'));
assert(contains(fileread(fullfile(out,'independent_audit.txt')),'PERIODWISE_OPERATORS_INDEPENDENT_AUDIT_PASS'));

names=string(summary.Properties.VariableNames(2:end));
cellNames=string(cells.Properties.VariableNames(4:end));
assert(numel(names)==15 && numel(cellNames)==14);
base=summary(summary.method=="Pair",:);
baseCells=sortrows(cells(cells.method=="Pair",:),{'alternative','criterion'});
others=summary(summary.method~="Pair",:);
sections=repmat("internal_ablation",height(others),1);
sections(ismember(others.method,main.method))="main_external";
sections(ismember(others.method,sens.method))="parameter_sensitivity";
assert(isequal([nnz(sections=="main_external"), nnz(sections=="parameter_sensitivity"), ...
    nnz(sections=="internal_ablation")],[9 5 3]));
byMetric=cell(height(others),1);
byCell=cell(height(others),1);
tol=1e-10;
similarity=ismember(names,["cubic_cosine","trend_S_Pearson_72_meanexpert"]);
direction=2*ismember(cellNames,"cubic_cosine")-1;
for j=1:height(others)
    method=others.method(j);
    same=sortrows(cells(cells.method==method,:),{'alternative','criterion'});
    assert(isequal(baseCells{:,1:2},same{:,1:2}));
    pairVals=base{1,cellstr(names)};
    otherVals=others{j,cellstr(names)};
    effect=pairVals-otherVals;
    defined=~similarity & otherVals~=0;
    effect(defined)=-100*effect(defined)./otherVals(defined);
    effect(~similarity & ~defined)=NaN;
    unit=repmat("percent",numel(names),1); unit(similarity)="absolute_difference";

    pairDiff=(baseCells{:,cellstr(cellNames)}-same{:,cellstr(cellNames)}).*direction;
    result=double(pairDiff>tol)-double(pairDiff<-tol);
    wins=sum(result==1,1); losses=sum(result==-1,1); ties=sum(result==0,1);
    for k=1:numel(cellNames)
        prior=official(official.baseline==method & official.metric==cellNames(k),:);
        if ~isempty(prior)
            assert(height(prior)==1 && isequal(prior{1,5:7},[wins(k) losses(k) ties(k)]));
        end
    end
    byMetric{j}=table(repmat(sections(j),numel(names),1),repmat(method,numel(names),1), ...
        names(:),pairVals(:),otherVals(:),effect(:),unit, ...
        [wins(:);NaN],[losses(:);NaN],[ties(:);NaN], ...
        'VariableNames',{'comparison_section','baseline','metric','SPC_OCA','baseline_value', ...
        'SPC_OCA_advantage','advantage_unit','SPC_OCA_wins','SPC_OCA_losses','ties'});
    tag=table(repmat(sections(j),height(same),1),repmat(method,height(same),1), ...
        'VariableNames',{'comparison_section','baseline'});
    byCell{j}=[tag same(:,1:2) array2table(result,'VariableNames',cellstr(cellNames))];
end
effects=vertcat(byMetric{:});
outcomes=vertcat(byCell{:});
assert(height(effects)==255 && height(outcomes)==612);
assert(all(sum(effects{~isnan(effects.SPC_OCA_wins),8:10},2)==36));
writetable(effects,fullfile(out,'method_comparison_effects.csv'));
writetable(outcomes,fullfile(out,'paired_cell_outcomes.csv'));

f=fopen(fullfile(root,'RUN_RESULTS.md'),'w','n','UTF-8');
assert(f>=0); cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'# Smart Grid §5.2 逐期外部算子 v1.1 本机结果\n\n');
fprintf(f,'正式数据来自 MATLAB R2023b 运行。Pair 为已归档的 SPC-OCA 集体轨迹。列中括号是 Pair 相对同行的有方向优势，正值有利于 Pair。损失用 (基线 − Pair) / 基线 × 100%%，cosine 和 pooled Pearson 用 Pair − 基线的绝对差。\n\n');
fprintf(f,'胜/负/平按 36 个方案–属性单元和 1e−10 容差比较。Pearson 使用合并的 72 个分数增量，没有逐单元胜负。内部消融单列。本实验比较逐期集结与归档轨迹，覆盖同一组输入和群体评价参照。\n\n');
preferred=["objective_F","common_pair_L","Hamming","cubic_cosine", ...
    "expert_score_state_MAE","expert_accuracy_state_MAE","worst_group_score_trend_MAE", ...
    "worst_group_accuracy_trend_MAE","trend_S_Pearson_72_meanexpert"];
head='F | L | Hamming | cubic cosine | S 状态 MAE | H 状态 MAE | 最坏组 S 过程 MAE | 最坏组 H 过程 MAE';
blocks=["main_external","parameter_sensitivity","internal_ablation"];
titles=["主对照（10 行）","预设参数敏感性（5 行）","内部机制消融（3 行）"];
for g=1:numel(blocks)
    fprintf(f,'## %s\n\n',titles(g));
    fprintf(f,'| 方法 | %s | pooled Pearson |\n',head);
    fprintf(f,'|---%s|\n',repmat('|---:',1,numel(preferred)));
    if g==1
        fprintf(f,'| Pair (SPC-OCA)');
        fprintf(f,' | %.6f',base{1,cellstr(preferred)});
        fprintf(f,' |\n');
    end
    subset=others.method(sections==blocks(g));
    for method=subset.'
        fprintf(f,'| %s',method);
        for metric=preferred
            row=effects(effects.baseline==method & effects.metric==metric,:);
            if row.advantage_unit=="percent"
                fprintf(f,' | %.6f (%+.2f%%)',row.baseline_value,row.SPC_OCA_advantage);
            else
                fprintf(f,' | %.6f (%+.6f)',row.baseline_value,row.SPC_OCA_advantage);
            end
        end
        fprintf(f,' |\n');
    end
    fprintf(f,'\n| 方法 | %s |\n',head);
    fprintf(f,'|---%s|\n',repmat('|---:',1,numel(preferred)-1));
    for method=subset.'
        fprintf(f,'| %s',method);
        for metric=preferred(1:end-1)
            row=effects(effects.baseline==method & effects.metric==metric,:);
            fprintf(f,' | %d/%d/%d',row.SPC_OCA_wins,row.SPC_OCA_losses,row.ties);
        end
        fprintf(f,' |\n');
    end
    fprintf(f,'\n');
end
fprintf(f,'## 完整数据与编码\n\n');
fprintf(f,'all_method_summary.csv 保留全部 18 个配置及 15 个指标。method_comparison_effects.csv 包含 17 组比较的 255 行指标结果。paired_cell_outcomes.csv 包含 612 个配对单元，1 为 Pair 胜，−1 为 Pair 负，0 为平。两份文件都在 outputs_MATLAB 目录，全部从正式 MATLAB CSV 派生。\n');
fprintf('Summary PASS: 18 methods, 255 metric comparisons, 612 paired cells; original counts match.\n');
end

