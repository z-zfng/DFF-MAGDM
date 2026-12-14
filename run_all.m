function out = run_all(stage)
% Reproduce the Smart Grid experiments.
if nargin<1, stage='all'; end
stage=char(stage);
assert(any(strcmp(stage,{'all','core','operators','input','temporal'})));
root=fileparts(mfilename('fullpath'));
originalPath=path;
restorePath=onCleanup(@()path(originalPath)); %#ok<NASGU>
addpath(fullfile(root,'matlab','production'),fullfile(root,'matlab','core'), ...
    fullfile(root,'matlab','core','verified_audit'), ...
    fullfile(root,'experiments','input_perturbation'), ...
    fullfile(root,'experiments','temporal_ablation'));
out=fullfile(root,'runs',char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out);
source=prepare_case_inputs(root);
if any(strcmp(stage,{'all','core'}))
    c=fullfile(out,'core');
    run_core_paper_data(fullfile(source,'data','smartgrid_2025_source_frozen.mat'),c);
    export_core_paper_metrics(c);
    run_decision_experiment(fullfile(out,'decision'),source,fullfile(c,'fresh_core.mat'));
end
if any(strcmp(stage,{'all','operators'}))
    a=fullfile(out,'aggregation');
    mkdir(a);
    copyfile(fullfile(root,'experiments','aggregation','*'),a);
    src=fullfile(a,'source'); mkdir(src);
    manifest=readtable(fullfile(a,'source_manifest.csv'),'TextType','string');
    for k=1:height(manifest)
        name=char(manifest.file(k));
        if strcmp(name,'raw_normalized_324.csv')
            file=fullfile(root,'data','smartgrid_raw_normalized_324.csv');
        else
            file=fullfile(root,'results','core',name);
        end
        copyfile(file,fullfile(src,name));
    end
    oldPath=path;
    addpath(a,'-begin');
    run_periodwise_operator_extension();
    path(oldPath);
    fprintf('For aggregation verification, see README.md.\n');
end
if any(strcmp(stage,{'all','input'}))
    p=fullfile(out,'input_perturbation');
    run_input_perturbation_formal(root,p);
    verify_input_perturbation_formal(root,p);
    review_ranking_cases_formal(root,p);
end
if any(strcmp(stage,{'all','temporal'}))
    t=fullfile(out,'temporal_ablation');
    run_temporal_topsis_ablation(root,t);
    verify_temporal_topsis_ablation(root,t);
end
fprintf('Outputs: %s\n',out);
end
