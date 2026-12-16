#define main scan_main
#include "scan.cpp"
#undef main
uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
struct Adm{int p,t,e;};
struct Panel{int a,s,t,r;float v[3];};
int main(int argc,char**argv){
 unordered_set<int> banned;ifstream b("flags_PRIVATE.bin",ios::binary);int n;while(b.read((char*)&n,4))banned.insert(n);
 assert(banned.size()>900);
 char buf[65536];unordered_map<int,int> born;
 gzFile pg=gzopen(argv[1],"rb");while(gzgets(pg,buf,sizeof(buf))){
 int p,age,yr;if(sscanf(buf,"%d,%*[^,],%d,%d",&p,&age,&yr)==3)born[p]=yr-age;
 }gzclose(pg);
 unordered_map<int,Adm> adm;
 gzFile ag=gzopen(argv[2],"rb");while(gzgets(ag,buf,sizeof(buf))){
 int p,a; char st[32],en[32];if(sscanf(buf,"%d,%d,%20[^,],%20[^,]",&p,&a,st,en)!=4)continue;
 if(!born.count(p)||num(st,4)-born[p]<18||banned.count(p))continue;
 adm[a]={p,when(st),when(en)};
 }gzclose(ag);
 ifstream f("lab_PRIVATE.bin",ios::binary|ios::ate);vector<Lab> z(f.tellg()/sizeof(Lab));f.seekg(0);f.read((char*)z.data(),z.size()*sizeof(Lab));assert(f.good());
 sort(z.begin(),z.end(),[](auto&x,auto&y){return tie(x.p,x.t,x.s,x.j)<tie(y.p,y.t,y.s,y.j);});
 cerr<<"filtered "<<banned.size()<<" BHB subjects, sorted "<<z.size()<<" events"<<endl;
 ofstream o("cases_PRIVATE.part",ios::binary);
 map<int,array<int,3>> ct;
 for(size_t i=0,l=0;i<z.size();i=l){
 int p=z[i].p;while(l<z.size()&&z[l].p==p)l++;
 if(banned.count(p))continue;
 vector<Panel> panels;
 for(size_t k=i,m;k<l;k=m){
 auto a=z[k];m=k+1;while(m<l&&z[m].s==a.s&&z[m].t==a.t)m++;
 if(!adm.count(a.a)||adm[a.a].p!=p||a.j!=0)continue;
 Panel x={a.a,a.s,a.t,a.t,{0,0,0}};int cnt[3]={};
 for(size_t h=k;h<m;h++)if(z[h].j<3&&z[h].a==a.a){x.v[z[h].j]=z[h].v;cnt[z[h].j]++;x.r=max(x.r,z[h].r);}
 if(cnt[0]==1&&cnt[1]==1&&cnt[2]==1&&x.v[0]>0&&x.v[1]>0&&x.v[2]>0)panels.push_back(x);
 }
 if(panels.empty())continue;
 int split=mix(p^20261216)%10;split=(split<7?0:split==7?1:2);
 set<int> done;
 for(auto x:panels){
 auto ad=adm.at(x.a);
 if(x.t<=ad.t||x.r>=ad.e)continue;
 // The earliest admission-grid origin for which this is the first complete panel.
 for(int org=max(0,(x.t-ad.t-720+359)/360)*360+ad.t;org<x.t;org+=360){
 if(x.r>=org+720)continue;
 bool first=true;for(auto q:panels)if(q.a==x.a&&q.t>org&&q.t<=x.t&&q.s!=x.s){first=false;break;}
 if(!first)continue;
 size_t start=lower_bound(z.begin()+i,z.begin()+l,org-4320,[](auto&y,int t){return y.t<t;})-z.begin();
 vector<Lab> hist;bool prior[11]={};
 for(size_t k=start;k<l&&z[k].t<=org;k++)if(z[k].r<=org){prior[z[k].j]=true;hist.push_back(z[k]);}
 sort(hist.begin(),hist.end(),[](auto&v,auto&w){return tie(v.r,v.t,v.j,v.s)<tie(w.r,w.t,w.j,w.s);});
 for(int j:{7,8,9,4}){
 if(done.count(j)&&done.count(j+20))continue;
 size_t k=start;
 while(k<l&&(z[k].j!=j||z[k].t<=org||z[k].a!=x.a))k++;
 if(k==l)continue;
 auto y=z[k];if(y.s==x.s||y.t<=x.r||y.t>org+720||y.t>ad.e||y.v<=0)continue;
 bool dup=false;for(size_t h=k+1;h<l&&z[h].t==y.t;h++)if(z[h].j==j)dup=true;
 if(dup)continue;
 for(int task:{j,j+20}){
 if(done.count(task)||(task==j&&prior[j]))continue;
 done.insert(task);ct[task][split]++;
 float row[10+48*4]={float(task),float(split),float((y.t-org)/720.),float((x.t-org)/720.),float((x.r-org)/720.),x.v[0],x.v[1],x.v[2],y.v,float(hist.size())};
 int r=10;
 for(int h=max(0,(int)hist.size()-48);h<(int)hist.size();h++){
 auto v=hist[h];row[r++]=v.j+1;row[r++]=v.v;row[r++]=(org-v.r)/4320.;row[r++]=(v.r-v.t)/4320.;
 }
 o.write((char*)row,sizeof(row));
 }
 }
 }
 }
 }
 for(auto [k,c]:ct)cerr<<"task "<<k<<" train "<<c[0]<<" dev "<<c[1]<<" test "<<c[2]<<endl;
 assert(o.good());o.close();rename("cases_PRIVATE.part","cases_PRIVATE.bin");cerr<<"done"<<endl;
}
