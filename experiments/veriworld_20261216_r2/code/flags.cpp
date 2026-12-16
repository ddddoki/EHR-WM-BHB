#include<bits/stdc++.h>
#include<zlib.h>
using namespace std;
struct Lab{int p,a,s,t,r,j;float v;};
int num(const char *c,int n){int a=0;while(n--)a=a*10+*c++-'0';return a;}
int when(const char* c){
 if(c[4]!='-'||c[10]!=' '||c[16]!=':')return 0;
 int y=num(c,4),m=num(c+5,2),d=num(c+8,2);
 if(m<3)y--,m+=12;
 return ((y*365+y/4-y/100+y/400+(153*(m-3)+2)/5+d-730000)*24+num(c+11,2))*60+num(c+14,2);
}
int main(int argc,char**argv){
 gzFile g=gzopen(argv[1],"rb");if(!g)return 2;gzbuffer(g,1<<20);
 ofstream o("flags_PRIVATE.part",ios::binary);
 int keys[]={50983,50902,50882,50931,50912,50971,51006,50813,50960,50970,51567};
 const char*units[]={"mEq/L","mEq/L","mEq/L","mg/dL","mg/dL","mEq/L","mg/dL","mmol/L","mg/dL","mg/dL","mmol/L"};
 static char buf[1<<20];long n=0,m=0;map<pair<int,string>,long> counts;
 while(gzgets(g,buf,sizeof(buf))){
 if(++n%20000000==0)cerr<<n<<" rows "<<m<<" retained"<<endl;
 char* c=buf,*f[12];bool ok=true;
 for(int i=0;i<11;i++){
 f[i]=c;
 if(i==8&&*c=='"'){c++;while(*c&&*c!='"')c++;if(*c)c++;}
 char *next=strchr(c,',');if(!next){ok=false;break;} *next=0;c=next+1;
 if(i==4){if(*f[4]!='5'){ok=false;break;}}
 if(i==4&&find(keys,keys+11,atoi(f[4]))==keys+11){ok=false;break;}
 }
 if(!ok)continue;
 if(atoi(f[4])==51567){int pid=atoi(f[1]);o.write((char*)&pid,4);}
 if(!*f[9]||strlen(f[6])!=19||strlen(f[7])!=19)continue;
 int j=find(keys,keys+11,atoi(f[4]))-keys;
 counts[{j,string(f[10])}]++;
 if(strcmp(units[j],f[10])&&(j>2&&j!=5||strcmp(f[10],"mmol/L")))continue;
 char *end;float v=strtof(f[9],&end);if(*end||!isfinite(v)||v<0||strpbrk(f[8],"<>"))continue;
 Lab z={atoi(f[1]),atoi(f[2]),atoi(f[3]),when(f[6]),when(f[7]),j,v};
 if(!z.p||!z.s||!z.t||z.r<z.t)continue;
 m++;
 }
 if(!gzeof(g)||gzclose(g)!=Z_OK||!o.good())return 3;
 o.close(); for(auto &it:counts)if(it.second>100)cerr<<it.first.first<<" "<<it.first.second<<" "<<it.second<<endl;
 rename("flags_PRIVATE.part","flags_PRIVATE.bin");cerr<<"finished "<<n<<" "<<m<<endl;
}
