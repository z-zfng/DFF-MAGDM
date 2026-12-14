function ff = time_fuse_dffsswa(z,timeWeights)
% Published DFFSSWA delta=-2 on collective T x A x C x 2 FFN tensor.
assert(ndims(z)==4 && size(z,4)==2,'Expected T x A x C x 2 FFN tensor');
T=size(z,1);w=timeWeights(:);
assert(length(w)==T && all(w>0) && abs(sum(w)-1)<1e-10);
u=z(:,:,:,1).^3;v=z(:,:,:,2).^3;
U=weighted_pm2(1-u,w);V=weighted_pm2(v,w);
ff=cat(3,reshape(max(0,1-U).^(1/3),[size(z,2),size(z,3),1]),...
         reshape(max(0,V).^(1/3),[size(z,2),size(z,3),1]));
assert(max(sum(ff.^3,3),[],'all')<=1+1e-8);
end
function y=weighted_pm2(x,w)
mask=any(x<=0,1);
safe=x;safe(safe<=0)=1;
inv2=bsxfun(@times,safe.^(-2),reshape(w,[],1,1));
y=sum(inv2,1).^(-.5);y(mask)=0;
y=reshape(y,size(x,2),size(x,3));
end
