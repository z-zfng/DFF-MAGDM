function h=paper_sha256(path)
fid=fopen(path,'rb');assert(fid>=0,'Cannot open %s',path);
c=onCleanup(@()fclose(fid));md=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
 u=fread(fid,1048576,'*uint8');if ~isempty(u),md.update(typecast(u,'int8'));end
end
h=lower(reshape(dec2hex(typecast(md.digest,'uint8'),2).',1,[]));
end
