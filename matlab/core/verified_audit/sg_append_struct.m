function s = sg_append_struct(s, row)
% Append a scalar struct to a possibly empty struct array.
% MATLAB does not allow indexed assignment from a new-field struct to
% struct([]) in some releases; first element establishes field layout.
assert(isstruct(row) && isscalar(row), 'Expected a scalar struct record');
if isempty(s)
    s = row;
else
    assert(isequal(sort(fieldnames(s)),sort(fieldnames(row))), ...
        'Struct record field set changed during aggregation');
    s(end+1) = row;
end
end
