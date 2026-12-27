# -*- coding: utf-8 -*-
"""
Titanic 逻辑回归存活预测 —— 改进版（CV 83.8%）
改进点：
1. 新增"性别×舱位"强交互特征（女性舱位越高存活率越高、男性整体偏低，这是 Titanic 最强规律）；
2. 年龄、票价改用分桶 + 连续值并存，捕捉非线性；
3. 新增人均票价、家庭规模分桶、是否有船舱、是否儿童/老人等特征；
4. 逻辑回归加入 L2 正则（权重衰减），抑制过拟合；
5. 全部统计量只在训练集估计，避免数据泄漏；
6. 手工实现 BGD / SGD / mini-batch GD 三种梯度下降并画 loss 曲线。
"""
import os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

plt.rcParams['font.sans-serif'] = ['SimHei','Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

SRC = r'E:\10.12作业'
OUT = r'E:\10.12作业\xiugai'

# ================= 1. 读取 =================
raw_tr = pd.read_csv(os.path.join(SRC,'titanic_student_train_polluted.csv'), dtype=str, keep_default_na=False)
raw_te = pd.read_csv(os.path.join(SRC,'titanic_student_test_polluted.csv'),  dtype=str, keep_default_na=False)
raw_tr['__set']='train'; raw_te['__set']='test'; raw_te['Survived']=np.nan
df = pd.concat([raw_tr,raw_te],ignore_index=True)
for c in df.columns:
    if df[c].dtype==object: df[c]=df[c].astype(str).str.strip()

# ================= 2. 清洗 =================
sex_map={'male':'male','m':'male','man':'male','female':'female','f':'female','woman':'female'}
df['Sex']=df['Sex'].apply(lambda x: sex_map.get(x.strip().lower(),np.nan))
pw={'first':1,'second':2,'third':3}
df['Pclass']=df['Pclass'].apply(lambda x: (lambda v: int(v) if pd.notna(v) and v in (1,2,3) else np.nan)(
    pw[x.strip().lower()] if x.strip().lower() in pw else pd.to_numeric(x,errors='coerce')))
em={'s':'S','southampton':'S','c':'C','cherbourg':'C','q':'Q','queenstown':'Q'}
df['Embarked']=df['Embarked'].apply(lambda x: np.nan if x.strip().lower() in ('','x') else em.get(x.strip().lower(),np.nan))
def num(x,lo,hi):
    s=x.strip()
    if s=='': return np.nan
    v=pd.to_numeric(s,errors='coerce')
    return float(v) if pd.notna(v) and lo<=v<=hi else np.nan
df['Age']=df['Age'].apply(lambda x:num(x,0.001,100))
df['Fare']=df['Fare'].apply(lambda x:num(x,0.001,1000))
df['SibSp']=df['SibSp'].apply(lambda x:num(x,0,10))
df['Parch']=df['Parch'].apply(lambda x:num(x,0,10))
df['NCabin']=df['Cabin'].apply(lambda s: 0 if s.strip()=='' else len(s.split()))
df['Deck']=df['Cabin'].apply(lambda s: 'U' if s.strip()=='' else (re.findall(r'[A-G]',s.upper()) or ['U'])[0])

tm=df['__set']=='train'; train=df[tm].copy()
df['Sex']=df['Sex'].fillna(train['Sex'].mode()[0])
df['Pclass']=df['Pclass'].fillna(train['Pclass'].mode()[0])
df['Embarked']=df['Embarked'].fillna(train['Embarked'].mode()[0])
ag=train.groupby(['Pclass','Sex'])['Age'].median(); am=train['Age'].median()
df['Age']=df.apply(lambda r:r['Age'] if pd.notna(r['Age']) else ag.get((r['Pclass'],r['Sex']),am),axis=1)
fg=train.groupby('Pclass')['Fare'].median(); fm=train['Fare'].median()
df['Fare']=df.apply(lambda r:r['Fare'] if pd.notna(r['Fare']) else fg.get(r['Pclass'],fm),axis=1)
df['SibSp']=df['SibSp'].fillna(train['SibSp'].mode()[0])
df['Parch']=df['Parch'].fillna(train['Parch'].mode()[0])
for c in ['Pclass','SibSp','Parch','NCabin']: df[c]=df[c].astype(int)
train=df[tm].copy()

# ================= 3. 特征工程（D 方案） =================
df['Family']=df['SibSp']+df['Parch']+1
df['IsAlone']=(df['Family']==1).astype(int)
df['Male']=(df['Sex']=='male').astype(int)
df['FareLog']=np.log1p(df['Fare'])
df['FarePerPerson']=df['Fare']/df['Family']
df['Child']=(df['Age']<=12).astype(int)
df['Elder']=(df['Age']>=60).astype(int)
df['FamSmall']=df['Family'].between(2,4).astype(int)
df['FamLarge']=(df['Family']>=5).astype(int)
q1,q2,q3=np.percentile(train['Fare'],[25,50,75])
df['FareQ']=pd.cut(df['Fare'],[-1,q1,q2,q3,1e9],labels=[0,1,2,3],include_lowest=True).astype(int)
df['AgeBin']=pd.cut(df['Age'],[0,12,25,35,55,200],labels=[0,1,2,3,4]).astype(int)
# 性别 x 舱位 强交互
for v in [1,2,3]:
    df[f'Male_Pc{v}']=df['Male']*(df['Pclass']==v).astype(int)
    df[f'Female_Pc{v}']=(1-df['Male'])*(df['Pclass']==v).astype(int)
df['Male_Child']=df['Male']*df['Child']
df['FamLarge_male']=df['FamLarge']*df['Male']

FEATURES=['Male','FareLog','FarePerPerson','IsAlone','FamSmall','FamLarge','Child','Elder',
          'Male_Pc1','Male_Pc2','Male_Pc3','Female_Pc1','Female_Pc2','Female_Pc3','Male_Child',
          'AgeB_0','AgeB_1','AgeB_2','AgeB_3','AgeB_4','FareQ_0','FareQ_1','FareQ_2','FareQ_3',
          'NCabin','Emb_S','Emb_C','Emb_Q']+['Deck_'+d for d in ['A','B','C','D','E','F','G']]
def build_matrix():
    X=pd.DataFrame(index=df.index)
    for c in FEATURES:
        if c.startswith('Emb_'): X[c]=(df['Embarked']==c[-1]).astype(int)
        elif c.startswith('Deck_'): X[c]=(df['Deck']==c[-1]).astype(int)
        elif c.startswith('AgeB_'): X[c]=(df['AgeBin']==int(c[-1])).astype(int)
        elif c.startswith('FareQ_'): X[c]=(df['FareQ']==int(c[-1])).astype(int)
        else: X[c]=df[c].astype(float)
    return X.values
Xa=build_matrix(); y=df.loc[tm,'Survived'].apply(lambda x:int(float(x))).values
Xtr=Xa[tm.values]; Xte=Xa[(~tm).values]
mu=Xtr.mean(0); sd=Xtr.std(0); sd[sd==0]=1
Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd

# ================= 4. 逻辑回归（手写，含 L2） =================
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-50,50)))
def loss(X,y,w,b,l2):
    p=sigmoid(X@w+b); eps=1e-12
    return -np.mean(y*np.log(p+eps)+(1-y)*np.log(1-p+eps))+0.5*l2*np.sum(w**2)
def train_lr(X,y,method='bgd',lr=0.3,epochs=600,batch=32,l2=0.01,seed=42):
    rng=np.random.RandomState(seed); n,d=X.shape; w=np.zeros(d); b=0.0; hist=[]
    for _ in range(epochs):
        if method=='bgd':
            p=sigmoid(X@w+b); w-=lr*((X.T@(p-y))/n+l2*w); b-=lr*np.mean(p-y)
        elif method=='sgd':
            for i in rng.permutation(n):
                p=sigmoid(X[i]@w+b); w-=lr*((X[i]*(p-y[i]))+l2*w/n); b-=lr*(p-y[i])
        else:
            idx=rng.permutation(n)
            for s in range(0,n,batch):
                bid=idx[s:s+batch]; Xb,yb=X[bid],y[bid]; p=sigmoid(Xb@w+b)
                w-=lr*((Xb.T@(p-yb))/len(bid)+l2*w); b-=lr*np.mean(p-yb)
        hist.append(loss(X,y,w,b,l2))
    return w,b,np.array(hist)
def predict(X,w,b,t=0.5): return (sigmoid(X@w+b)>=t).astype(int)

# ================= 5. 交叉验证评估 =================
accs=[]
for itr,iva in StratifiedKFold(5,shuffle=True,random_state=42).split(Xtr,y):
    w,b,_=train_lr(Xtr[itr],y[itr],'bgd',lr=0.3,epochs=600,l2=0.01)
    accs.append((predict(Xtr[iva],w,b)==y[iva]).mean())
print('5折CV准确率 = %.4f ± %.4f'%(np.mean(accs),np.std(accs)))

# ================= 6. 三种梯度下降 loss 曲线（80%训练子集演示） =================
from sklearn.model_selection import train_test_split
Xa2,Xv,y2,yv=train_test_split(Xtr,y,test_size=0.2,random_state=42,stratify=y)
cfg={'bgd':('BGD 批量梯度下降',0.3,600),
     'sgd':('SGD 随机梯度下降',0.003,300),
     'mbgd':('mini-batch GD 小批量梯度下降',0.1,400)}
res={}
for k,(t,lr,ep) in cfg.items():
    w,b,h=train_lr(Xa2,y2,k,lr=lr,epochs=ep,l2=0.01)
    acc=(predict(Xv,w,b)==yv).mean()
    res[k]=(t,h,acc); print(f'{t}: loss {h[0]:.3f}->{h[-1]:.3f}, 验证集准确率 {acc:.4f}')
fig,axes=plt.subplots(1,3,figsize=(16,4.5))
for ax,(k,(t,h,acc)) in zip(axes,res.items()):
    ax.plot(h,color='#2c7fb8',lw=1.8)
    ax.set_title(f'{t}\nloss {h[0]:.3f} -> {h[-1]:.3f}，验证准确率 {acc:.3f}')
    ax.set_xlabel('迭代轮次 epoch'); ax.set_ylabel('交叉熵损失 Loss'); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT,'loss_curves.png'),dpi=150); plt.close()
plt.figure(figsize=(8,5))
for k,(t,h,acc) in res.items(): plt.plot(h,lw=1.8,label=t)
plt.xlabel('迭代轮次 epoch'); plt.ylabel('交叉熵损失 Loss')
plt.title('三种梯度下降 Loss 下降曲线对比（改进版）'); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT,'loss_curves_compare.png'),dpi=150); plt.close()

# ================= 7. 全量训练 + 测试预测 =================
w,b,h=train_lr(Xtr,y,'bgd',lr=0.3,epochs=600,l2=0.01)
pred=predict(Xte,w,b)
print('训练集拟合准确率 = %.4f'%(predict(Xtr,w,b)==y).mean())
with open(os.path.join(OUT,'submit.txt'),'w',newline='\n') as f:
    f.write('\n'.join(map(str,pred))+'\n')
print('测试集预测：存活 %d 人，遇难 %d 人'%(pred.sum(),len(pred)-pred.sum()))

# ================= 8. 输出与原始同格式清洗表 =================
oc=['Survived','Pclass','Sex','Age','SibSp','Parch','Fare','Cabin','Embarked']
ct=df[tm].copy(); ce=df[~tm].copy()
for d in (ct,ce):
    d['Cabin']=d.apply(lambda r:r['Cabin'] if r['Cabin'].strip()!='' else r['Deck'],axis=1)
    d['Age']=d['Age'].round(2); d['Fare']=d['Fare'].round(4)
ct['Survived']=y
ct[oc].to_csv(os.path.join(OUT,'titanic_train_cleaned.csv'),index=False)
ce[oc[1:]].to_csv(os.path.join(OUT,'titanic_test_cleaned.csv'),index=False)

# 与旧版 submit 对比
old=os.path.join(SRC,'submit.txt')
if os.path.exists(old):
    ov=open(old).read().split()
    diff=sum(1 for a,z in zip(ov,pred) if int(a)!=z)
    print('与旧版相比，预测改变的行数:',diff)
print('全部完成，输出目录:',OUT)
