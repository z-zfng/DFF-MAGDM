function root = prepare_case_inputs(repo)
% Locate and verify the frozen case inputs.
root=fullfile(repo,'data','input');
assert(strcmp(paper_sha256(fullfile(root,'data','smartgrid_2025_source_frozen.mat')), ...
    '5e8019a1901347bc67809bc0f25f873933a40207a55724f86bc7b691fcbeb32d'));
assert(strcmp(paper_sha256(fullfile(root,'results','scenario_weights.csv')), ...
    '87b584662b39a014ce683274538cf3c55c1711ffaed3579d55cb3c1c438d6885'));
end
