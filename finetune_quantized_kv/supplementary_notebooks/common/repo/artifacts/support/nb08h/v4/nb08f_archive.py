"""Archive only this fresh run's fitted checkpoints, optionally directly from RAM."""
import argparse,hashlib,json,os,stat,sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--file',type=Path,required=True);parser.add_argument('--fd',type=int);a=parser.parse_args()
    p=a.file;r=Path(os.environ['KV_REPO']);assert p.is_relative_to(r/'reviewer_results/08h_remaining_full_grid') and p.suffix=='.pt'
    if a.fd is not None:
        assert not p.exists() and not p.is_symlink()
        assert os.readlink(f'/proc/self/fd/{a.fd}').startswith('/memfd:nb08h-checkpoint-')
        assert stat.S_ISREG(os.fstat(a.fd).st_mode)
        source=os.fdopen(os.dup(a.fd),'r+b')
    else:
        assert p.is_file() and not p.is_symlink();source=p.open('rb')
    import boto3
    if os.environ.get('KV_S3_SECRET_KEY'):
        client=boto3.client('s3',endpoint_url=os.environ.get('KV_S3_ENDPOINT','http://ceph-com.msk.avito.ru/'),aws_access_key_id=os.environ.get('KV_S3_ACCESS_KEY','search'),aws_secret_access_key=os.environ['KV_S3_SECRET_KEY'])
    else:
        sys.path.insert(0,'/app/.reviewer-results-s3-aab1bgil');from transfer import S;client=S
    key='reviewer_results_kv_paper/'+p.relative_to(r/'reviewer_results').as_posix()
    with source:
        source.seek(0);digest=hashlib.file_digest(source,'sha256').hexdigest();size=source.seek(0,os.SEEK_END);source.seek(0)
        client.upload_fileobj(source,'search',key)
    response=client.get_object(Bucket='search',Key=key);h=hashlib.sha256();total=0
    for data in response['Body'].iter_chunks(8*1024*1024):h.update(data);total+=len(data)
    response['Body'].close();assert h.hexdigest()==digest and total==size
    record=dict(file=p.name,sha256=digest,bytes=size,s3_uri='s3://search/'+key,readback_verified=True,source_storage='anonymous_RAM' if a.fd is not None else 'local_checkpoint')
    dest=p.with_name(p.name+'.archive.json');temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2));temp.replace(dest)
    if a.fd is None:p.unlink()
    print(json.dumps(record))
if __name__=='__main__':main()
