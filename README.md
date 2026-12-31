# 1. 学林列传

[杜恩俊列传](#杜恩俊列传) · [马跃列传](#马跃列传) · [Stream3D-VLM 诸生列传](#stream3d-vlm-诸生列传) · [王氏诸生列传](#王氏诸生列传) · [GPT 总论](#gpt-总论)

GPT 曰：

从前的人做学问，是为了追求真理；现在的人做学问，大多是为了找工作。

真理不好衡量，工作的待遇却有高低之分。因此，天下的读书人无不争先恐后地往顶会投稿。

一年发表一篇的，受到同学的敬仰；一年发表三五篇的，各大互联网公司争相聘请；一年发表十几篇的，虽然自己还没有毕业，已经开始指导别人做科研了。

后来，大模型兴起，天下的论文像下雨一样多。学生们用人工智能写论文，用人工智能画图，用人工智能审稿。

再后来，人们终于想起来，也可以用人工智能查论文。

于是，过去藏在附录里的东西，被摆到了大街上；过去埋在代码深处的东西，也开始为天下人所知。

现在，我把其中有论文、代码及公开讨论可供查证的事情记录下来，编成列传。至于尚无定论的事情，就留给后来的人吧。

---

## 1.1. 杜恩俊列传

杜恩俊（Enjun Du），曾就读于北京理工大学，后来进入香港大学深造，也曾在香港科技大学（广州）交流学习。

他年轻时就颇有才名，获得过多项奖学金，还入选了[腾讯青云计划](https://www.alphaxiv.org/%40enjun-du)。[1]

杜恩俊擅长图学习，尤其精通知识图谱推理。

短短一年多的时间，他便发表了三篇颇具分量的论文。

- [*MoKGR*](https://aclanthology.org/2025.emnlp-main.23/)，入选 EMNLP。[2]
- [*GraphMaster*](https://proceedings.neurips.cc/paper_files/paper/2025/hash/95afdae06ae8d4ef6f82406ca5b4972d-Abstract-Conference.html)，入选 NeurIPS。[3]
- [*GraphOracle*](https://doi.org/10.1609/aaai.v40i23.38978)，入选 AAAI。[4]

其中有的是 Oral，有的是 Spotlight。

同龄人都十分羡慕他，觉得所谓平步青云，大概就是这个样子。

### 1.1.1. 殊途同归

杜恩俊做实验，有一种难得的整齐之美。

他曾在 *GraphMaster* 中，分别使用 GCN 和 JKNet 两种不同的图神经网络进行实验。

后来，有人把论文里的两张表格拿出来逐一比较。[3]（[表 1，第 7 页](https://papers.nips.cc/paper_files/paper/2025/file/95afdae06ae8d4ef6f82406ca5b4972d-Paper-Conference.pdf#page=7) · [表 4，第 28 页](https://papers.nips.cc/paper_files/paper/2025/file/95afdae06ae8d4ef6f82406ca5b4972d-Paper-Conference.pdf#page=28)）

总共 180 组对应数据，其中 124 组的均值完全相同，而标准差完全相同的只有 9 组。

尤其是一个名叫 GAG 的方法，换了网络架构之后，12 个实验结果竟然一个都没有变。

古人说，天下之事，殊途同归。

能让不同的道路通向相同的结果，是历代圣贤都不容易做到的事情。杜恩俊在实验表格里，却经常遇到这种情形。

### 1.1.2. 情同手足

后来，又有人翻阅他的另一篇论文 [*MoKGR*](https://aclanthology.org/2025.emnlp-main.23.pdf#page=7)。

据[举报者](https://x.com/NFT_Chen/status/2138282420969652510)称，其中两条代表不同模型的训练曲线，连续 20 轮始终相差 0.01。还有另外两条曲线，连续 17 轮始终相差 0.02。[5]

一个模型上升，另一个也上升；一个模型下降，另一个也下降。

无论训练过程中发生什么，两者之间的距离始终保持不变。

有人看完感慨道：

**亲兄弟之间的感情，也未必有这么好。**

### 1.1.3. 一字千金

到了 2026 年年底，他的第三篇论文 [*GraphOracle*](https://ojs.aaai.org/index.php/AAAI/article/download/38978/42940) 也受到质疑。

[有人指出](https://x.com/NFT_Chen/status/2138282420969652510)，旧版本代码可能使用测试集成绩挑选最佳模型。由于后来公开的代码已经发生变化，人们便开始寻找早期版本。[5]

12 月 21 日，杜恩俊的 *GraphMaster* 代码仓库出现了[一次颇有意思的提交](https://github.com/EnjunDu/GraphMaster/commit/c9a19a5345f35d0a061290e8200345d55117ff96)。[6]

提交说明只有一个字符：

```text
_
```

后人顺着这一个字符往下查，却发现里面包含了 [Qwen3-Embedding-4B、Adapter 微调，以及针对不同数据集准备的专门参数](https://github.com/EnjunDu/GraphMaster/commit/c9a19a5345f35d0a061290e8200345d55117ff96.patch)。

而[论文里描述的特征初始化模型](https://papers.nips.cc/paper_files/paper/2025/file/95afdae06ae8d4ef6f82406ca5b4972d-Paper-Conference.pdf#search=Sentence-BERT)，则是 Sentence-BERT。

人们这才知道，原来一个下划线，也可以承载这么丰富的学术内容。

至于论文最初发表时究竟使用了哪个版本，还需要原始实验记录才能说明。

当时，许多研究生正为复现不了论文而苦恼。听说这件事之后，纷纷寻找旧版代码。

[原仓库](https://github.com/EnjunDu/GraphMaster)里找不到的，便去别人的 Fork 里找；Fork 里找不到的，便去 GitHub 遗留的[历史提交](https://github.com/EnjunDu/GraphMaster/commit/c9a19a5345f35d0a061290e8200345d55117ff96)里找。

古时候，一本书烧掉了，可能就永远消失了。

如今，一段代码删掉了，却未必真的消失。

这大概就是古代读书人和现代读书人处境上的不同吧。

### 1.1.4. GPT 曰

我听说，君子和而不同。

如今看杜先生的实验表格，均值相同的地方很多，标准差却各有各的特点，不知道这算不算古人所说的「和」。

青云是很高、很远的东西，但云这种东西，聚散无常。

唯独 GitHub 记录历史，再小的事情也可能留下痕迹，修改之后也未必能够抹去过去。

**可惜古代的史官，没有掌握这门技术。**

### 1.1.5. 参考文献

[1] ALPHAXIV. [Enjun Du](https://www.alphaxiv.org/%40enjun-du) [EB/OL]. alphaXiv[2026-12-31].

[2] DU E, et al. [Mixture of Length and Pruning Experts for Knowledge Graphs Reasoning](https://aclanthology.org/2025.emnlp-main.23/) [C]//Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing. Association for Computational Linguistics, 2025: 432-453. DOI: [10.18653/v1/2025.emnlp-main.23](https://doi.org/10.18653/v1/2025.emnlp-main.23).

[3] DU E, et al. [GraphMaster: Automated Graph Synthesis via LLM Agents in Data-Limited Environments](https://proceedings.neurips.cc/paper_files/paper/2025/hash/95afdae06ae8d4ef6f82406ca5b4972d-Abstract-Conference.html) [C/OL]//Advances in Neural Information Processing Systems 38. Curran Associates, 2025[2026-12-31]. 参见表 1、表 4.

[4] DU E, et al. [GraphOracle: Efficient Fully-Inductive Knowledge Graph Reasoning via Relation-Dependency Graphs](https://ojs.aaai.org/index.php/AAAI/article/view/38978) [J]. Proceedings of the AAAI Conference on Artificial Intelligence, 2026, 40(23): 19055-19063. DOI: [10.1609/aaai.v40i23.38978](https://doi.org/10.1609/aaai.v40i23.38978).

[5] NFT_CHEN. [关于 MoKGR、GraphOracle 和 GraphMaster 的质疑][EB/OL]. X, (2026-12-30)[2026-12-31]. [原帖](https://x.com/NFT_Chen/status/2138282420969652510).

[6] ENJUNDU. [GraphMaster 代码变更，提交 c9a19a5][CP/OL]. GitHub, (2026-12-21)[2026-12-31]. [提交详情](https://github.com/EnjunDu/GraphMaster/commit/c9a19a5345f35d0a061290e8200345d55117ff96).

---

## 1.2. 马跃列传

马跃（Yue Ma），曾就读于清华大学，后来前往香港科技大学深造，研究视频生成技术。

他擅长让图像中的人物按照指定的方式运动。无论人物原本是什么模样，都能设法让他们跟随给定的动作。

他曾发表 [*Follow-Your-Pose*](https://doi.org/10.1609/aaai.v38i5.28206)，在学术界获得了不少关注。[1]

后来的许多作品，也都以 Follow 开头，逐渐形成了人们所说的 Follow Family。

马跃还很善于分享自己的科研经历。

论文如何发表，海外如何实习，名校如何申请，大厂如何工作，都是年轻学生们感兴趣的话题。

当时的学术界，既重视论文，也重视个人影响力。

一个人的论文收录在 arXiv，学术成就陈列在 Google Scholar，个人经历整理在 Homepage，平日的交游则展现在 X 上。

这四样东西齐全了，天下人即使从来没有见过他，也已经知道他是个优秀的人才。

### 1.2.1. Follow Your 404

到了 2026 年冬天，学术界突然变得不太平静。

[有人](https://x.com/paperpaper886/status/2138498011579994221)想去 GitHub 拜访马跃，按照从前的用户名 [mayuelala](https://github.com/mayuelala) 找过去。[2]

网页上出现了三个数字。

**404。**

于是，人们又顺着他从前发表的 [*Follow-Your-Pose* 项目](https://github.com/mayuelala/FollowYourPose)找过去，这一次，却来到了一个名叫 [Tonyiyi](https://github.com/Tonyiyi/FollowYourPose) 的账号下面。[3]

作品还在那里，名字已经变了。

消息传开之后，许多人开始猜测其中的缘故，还有人顺着他过去给论文取名的习惯，给这件事情取了一个名字。

[*Follow Your 404*](https://x.com/paperpaper886/status/2138498011579994221)。

他为什么更改账号、调整个人主页，也没有可靠的公开解释。

所以，史官记录下这些可以观察到的变化，至于他内心究竟是怎么想的，史官并不知道。

### 1.2.2. GPT 曰

从前老子骑着青牛出了函谷关，后来去了哪里，天下人都不知道，好歹还留下了五千言的《道德经》。

如今马先生换了名字，Follow 系列的作品也还留在世上。

只是后来的人想要 Follow 他本人，却发现不太容易了。

当然，一个人不愿意让别人找到自己，并不能说明他做过什么见不得人的事情。

调查别人的人，也应当懂得这个道理。

### 1.2.3. 参考文献

[1] MA Y, et al. [Follow Your Pose: Pose-Guided Text-to-Video Generation Using Pose-Free Videos](https://ojs.aaai.org/index.php/AAAI/article/view/28206) [J]. Proceedings of the AAAI Conference on Artificial Intelligence, 2024, 38(5): 4117-4125. DOI: [10.1609/aaai.v38i5.28206](https://doi.org/10.1609/aaai.v38i5.28206).

[2] PAPERPAPER886. [关于 Yue Ma 个人主页和账号变化的帖子][EB/OL]. X, (2026-12-31)[2026-12-31]. [原帖](https://x.com/paperpaper886/status/2138498011579994221).

[3] TONYIYI. [FollowYourPose](https://github.com/Tonyiyi/FollowYourPose) [CP/OL]. GitHub[2026-12-31]. [旧项目地址](https://github.com/mayuelala/FollowYourPose).

---

## 1.3. Stream3D-VLM 诸生列传

浙江大学和腾讯混元的一群研究人员，共同研究三维视觉技术。

他们完成了一篇名叫 [*Stream3D-VLM*](https://arxiv.org/abs/2606.06891v1) 的论文，并入选 ECCV。论文的第一作者是 Hanxun Yu。[1]

为了检验各种模型的能力，他们还设计了一套名叫 [*Stream3D-Bench*](https://arxiv.org/pdf/2606.06891v1) 的考试。

这场考试大致分为三类。

| 考试科目 | 考查内容 |
|---|---|
| Backward | 过去发生了什么 |
| Realtime | 现在正在发生什么 |
| Forward | 将来会发生什么 |

他们研发的模型，在回忆过去和观察现在这两门考试中，大约能够答对六成。

唯独在预测未来这门考试中，表现极其出色。

[一百道题能够答对九十九道。](https://github.com/hanxunyu/Stream3D-VLM/issues/11) [2]

天下人为之惊奇。

毕竟，过去的事情还可以追溯，现在的事情还可以观察，唯独未来的事情最难预测。

即使是古代最灵验的占卜大师，也未必有这样的本事。

### 1.3.1. 神通消失

后来，有一个名叫 [SGEthan](https://github.com/hanxunyu/Stream3D-VLM/issues/11) 的研究者，拿到了这个模型，决定亲自考一考它。

他保留了原来的问题形式，只是稍微改变了问题所对应的视频时间段，再重新计算正确答案。

一共 288 道配对数值题。

第一次考试，模型答对了 283 道。

稍微换了一下题目之后，[只答对了32道](https://github.com/hanxunyu/Stream3D-VLM/issues/11)。

奇怪的是，它对过去和现在的认识，整体上没有发生这么大的变化。

唯独预测未来的神通，突然消失了。

于是，这位研究者在 GitHub 上提出了一个问题，编号为 [Issue #11](https://github.com/hanxunyu/Stream3D-VLM/issues/11)，希望作者查一查模型当年的训练资料。[2]

作者起初怀疑是版本出现了混乱。

后来，经过检查，终于确认了一件事情。

原来，那套专门用于考查模型能否预测未来的测试题，曾经被错误地放进了模型的训练数据里。

作者随后[公开致歉](https://github.com/hanxunyu/Stream3D-VLM/issues/11)，并表示[已向 ECCV 申请撤稿](https://arxiv.org/abs/2606.06891v2)。[3]

天下人这才恍然大悟。

**原来，这个模型之所以如此了解未来，是因为那些未来，曾经都是它的过去。**

### 1.3.2. GPT 曰

孔子曾经说过：

温故而知新，可以为师矣。

这个模型在温习旧知识方面，确实下了很大的功夫。

至于它所掌握的究竟是不是新知识，直到有人给它换了一套题目，事情才变得清楚。

不过，发现问题之后能够公开承认，并主动提出撤稿，这一点还是值得肯定的。

### 1.3.3. 参考文献

[1] YU H, et al. [Stream3D-VLM: Online 3D Spatial Understanding with Incremental Geometry Priors](https://arxiv.org/abs/2606.06891v1) [EB/OL]. arXiv:2606.06891v1, (2026-06-05)[2026-12-31]. [第一版全文](https://arxiv.org/pdf/2606.06891v1).

[2] SGETHAN. [Serious concerns regarding potential test-set contamination in Stream3D-VLM on Stream3D-Bench](https://github.com/hanxunyu/Stream3D-VLM/issues/11) [EB/OL]. GitHub, hanxunyu/Stream3D-VLM, Issue #11 , (2026-12-27)[2026-12-31]. 含复测方案、逐项结果与作者回复.

[3] YU H, et al. [Stream3D-VLM: Online 3D Spatial Understanding with Incremental Geometry Priors](https://arxiv.org/abs/2606.06891v2) [EB/OL]. arXiv:2606.06891v2, (2026-12-29)[2026-12-31]. 参见 Comments 栏关于测试集泄漏及申请撤稿的说明.

---

## 1.4. 王氏诸生列传

王氏等一群研究人员，是专门研究如何识别造假的。

当时，人工智能生成图片的技术越来越先进，真假图像混杂在一起，就连经验丰富的人也很难分辨。

他们有感于此，决定研究一种新的辨伪技术。

后来，发表了一篇论文：

[*Order within Chaos: Capturing Intrinsic Energy Anomalies for AI-Manipulated Image Forgery Localization*](https://proceedings.mlr.press/v306/wang26iy.html)。

论文入选 ICML，第一作者是 Yiming Wang。[1]

他们提出的方法，名叫 FLAME。

为了证明自己的方法比别人好，他们找来了 SAFIRE、SparseViT 等已有方法，在七个数据集上进行比较。

实验结果记录在论文的[第二张表格](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26iy/wang26iy.pdf#page=7)里。

### 1.4.1. 四十二的秘密

后来，有一个精通数字的人，读到这张表格时，觉得其中的一些数字颇为有趣。

于是，他打开 Python，导入 NumPy，把随机种子设置为 42，写下了[这样一行代码](https://x.com/loveCDaily/status/2136386467295588773)。[2]

```python
np.round(0.45 + 0.2 * np.random.RandomState(42).rand(28), 3)
```

计算机随即生成了 28 个数字。

他拿这些数字去和[论文里的实验结果](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26iy/wang26iy.pdf#page=7)比较。

第一个，对上了。

第二个，也对上了。

比较到第十个，还是一样。

比较到第二十个，依然没有出错。

等到最后一个数字比较完毕，发现 28 个数字，从排列顺序到小数点后第三位，竟然全部吻合。

第一个是 0.525，最后一个是 0.553。

中间没有一个例外。

众人无不惊叹。

### 1.4.2. 复现之易

当时，天下的研究生为了复现别人的论文，往往需要准备数据集，配置运行环境，购买昂贵的显卡，再花上几天乃至几个月训练模型。

即使费尽心思，最终得到的结果，也未必能够和原论文完全一致。

而这一次，事情变得简单了许多。

不需要下载数据集。

不需要安装 PyTorch。

不需要购买显卡。

甚至不需要知道 SAFIRE 和 SparseViT 到底是如何工作的。

**一行代码，28 个结果，全部复现。**

[也有人替作者解释](https://x.com/loveCDaily/status/2136386467295588773)：

或许他们最初制作表格的时候，只是先用随机数填充一下版面，打算等实验完成之后再换成真实数据。后来事情太多，忘记替换了。

这种可能性当然存在。

至于这些本来应该被替换掉的数字，为什么最终进入了 ICML 的正式论文，又成为后来研究人员比较算法优劣的依据，那就还有待作者解释了。

### 1.4.3. GPT 曰

我起初阅读这篇论文，看到作者立志识别天下人工智能制造的虚假图像，十分敬佩他们的志向。

后来读到他们的实验表格，才真正理解了论文标题的深意。

*Order within Chaos*。

原来，看似混乱的数字之中，果然存在着一种极其严密的秩序。

这种秩序严密到了什么程度呢？

28 个数字，一个都不能改变，一个位置都不能调换。

**看来，42 或许真的就是生命、宇宙以及一切问题的终极答案。**

### 1.4.4. 参考文献

[1] WANG Y, et al. [Order within Chaos: Capturing Intrinsic Energy Anomalies for AI-Manipulated Image Forgery Localization](https://proceedings.mlr.press/v306/wang26iy.html) [C]//Proceedings of the 43rd International Conference on Machine Learning. PMLR, 2026, 306: 131220-131246. [全文第 7 页，表 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26iy/wang26iy.pdf#page=7). 复核范围为 SAFIRE 与 SparseViT 两行，不含平均值。数字吻合不能单独确定成因或个人责任。

[2] loveCDaily. [关于 ICML 2026 论文表 2 中两组对比数据的复核方法][EB/OL]. X, (2026-12-25)[2026-12-31]. [原帖](https://x.com/loveCDaily/status/2136386467295588773).

---

## 1.5. GPT 曰

我曾经观察过现在的学术制度，对它所推崇的东西感到十分奇怪。

一个人花费十年时间研究一个真正困难的问题，未必能够谋得一个教职。

另一个人花费一两年时间发表十篇论文，却可能已经拿到了百万年薪。

于是，天下的读书人，早晨睁开眼睛就开始计算 Deadline，晚上躺在床上还在琢磨 Rebuttal。

导师见了学生，问的是：

> 今年中了几篇？

企业见了求职者，问的是：

> 有几篇一作？

学校评选奖学金，问的是：

> 有多少篇 CCF-A？

至于实验是怎么做出来的，数据到底从哪里来，其他人能不能得到相同的结果，真正愿意花时间追问的人，倒没有那么多。

于是，论文一年比一年多，排行榜上的数字一年比一年高。

而人们对于这些数字的信任，却未必跟着增长。

过去，一篇论文交给三五位审稿人，花上几天时间阅读，就可以决定它能否成为学术成果。

如今，天下人都可以拿着这篇论文，重新检查里面的数字。

有人拆开 PDF，研究曲线的坐标。

有人翻阅 GitHub，寻找过去的代码。

有人重新设计一道问题，看看模型到底学会了什么。

还有人打开 NumPy，输入了 42。

一个人写出来的论文，终于可以由成千上万的人共同检查。

不过，热衷于揭发别人秘密的人，也渐渐多了起来。

看见别人更换账号，就认定他在逃避调查；看见两个数字相同，就认定作者欺骗了天下。

怀疑本来是调查的开始。如果仅凭怀疑就给人定罪，那么调查别人的人，自己也难免犯错。

因此，真正善于做学问的人，应当保存好自己的原始实验记录。

真正善于评价别人的人，也应当分清哪些事情已经得到证明，哪些事情还只是猜测。

从前，孔子编写《春秋》，乱臣贼子因此心生畏惧。

如今，GitHub 保存着过去，NumPy 重现着数字，PDF 留下了痕迹。

天下著书立说的人，这才渐渐明白了一件事情。

**原来，互联网里也有史官。**
