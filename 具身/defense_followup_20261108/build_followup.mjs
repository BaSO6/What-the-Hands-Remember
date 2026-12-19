export const FONT = 'Arial Unicode MS';
export const COLORS = {ink:'#17354B',teal:'#087F8C',muted:'#556773',light:'#EEF4F7',amber:'#9B5B16',white:'#FFFFFF',line:'#CCD8DF'};
const ROOT='/Users/liubeibeizzicloud.com/Documents/ChatGPT/具身';
const S={
 side:`${ROOT}/robot_coupling_lab/side_prompt_pair_20261108/RESULTS_zh.md`,
 audit:`${ROOT}/robot_coupling_lab/cloud_results/review_20261108/LOCAL_RESULTS_zh.md`,
 parts:`${ROOT}/robot_coupling_lab/cloud_results/snapshot_20261108_complete/runs/path_patch_fp32_v3/results.jsonl`,
 toy:`${ROOT}/proposal/toy_accuracy_table.tex`,
 prop:`${ROOT}/proposal/toy_evidence/PROPOSITION.md`,
 branch:`${ROOT}/robot_coupling_lab/cloud_results/snapshot_20261108_complete/runs/branches_pilot0_v1/summary.jsonl`,
 filter:`${ROOT}/robot_coupling_lab/cloud_results/snapshot_20261108_complete/runs/analysis_discovery_v1/selection_distribution.json`
};

export const SLIDES=[
 {title:'这种内部变化，是否有利于任务？',subtitle:'衔接已完成的导数推导：从“改变动作偏好”继续问“改变得是否正确”',kind:'bridge',
  table:[['刚才得到的量','接下来必须补上的量'],['物理变化对两个动作相对分数的影响','两个动作在环境中的实际后果'],['内部向量中影响动作选择的方向','保留这部分信息后，新任务是否更好']],
  takeaway:'研究对象收窄为：有限经验中，哪些关系必须保留才能支持正确选择。',
  notes:'前面的推导说明，物理状态的变化会怎样通过模型内部向量，改变两个动作的相对偏好。但这个导数还没有使用环境结果，因此它不能告诉我们改变是否有用。接下来，我先用实验区分模型有反应和任务做得更好，再把问题落到经验表示：在有限记忆里，哪些对象、顺序和任务条件必须保留，才能让下一次动作选择更好。这是对前面推导用途的收窄，不需要推翻刚才的计算。',seconds:45,sources:[]},
 {title:'只换 left/right，输出改变，放置尚未可靠',subtitle:'同一初始图像和关节状态，固定模型；3个配对初态，每条执行220步',kind:'table',
  table:[['初态','32位概率差异 KL','left终点 / cm','right终点 / cm','完整几何判据'],['0','0.06570','-1.86','-0.65','均未达到'],['1','0.75541','0.42','0.77','均未达到'],['2','0.38844','0.09','-2.20','均未达到']],widths:[100,240,250,250,320],
  caption:'负值为相机视角的左侧。32位仅检查固定前缀计算；六条执行使用BF16。几何判据尚未独立验证可行性。',
  takeaway:'支持“指令参与动作计算”；尚不支持“可靠完成左右目标”。',
  notes:'我先做一个尽量小的输入比较。两条完整指令仅left和right不同，每一对都恢复相同起点。三个初态的动作概率都改变，第一步命令也已经不同。换成32位计算检查后，概率差异依然存在，所以整体指令效应不能仅用BF16运算取整解释。但是，六次执行都没有达到预先写定的完整左右放置判据。有些初态甚至没有完成抓取。因此，我现在只能说指令进入了计算，不能把没有完成任务直接归因于左右语义。新目标还缺少独立的可行性验证。',seconds:55,sources:[S.side]},
 {title:'相同输入变化，可在内部产生相反的动作影响',subtitle:'分别改变某一层接收的内容，或从各输入位置读取信息的比例',kind:'table',
  table:[['位置','仅改变内容：分数差变化','仅改变读取比例：分数差变化','能够说明什么'],['第16层','-0.06359','+0.44046','同一候选对，作用方向相反'],['第28层','+0.13814','-0.13243','影响方向随内部位置改变'],['空替换','0','0','替换操作本身没有产生分数差']],widths:[160,320,350,330],
  caption:'数值为两个固定候选的对数概率比分量替换效应。单位置替换不能等同于完整物理执行。',
  takeaway:'值得跟踪的是“把哪个动作推高了多少”，以及被推高动作的后果。',
  notes:'前面得到的内部向量变化，还可以继续拆开。一个位置提供什么内容，与模型从这个位置读取多少，是可以分别改变的。这里我只替换一个层、一个读出位置的对应部分，再看两个固定候选的相对分数。第16层，内容改变使分数差下降，读取比例改变却使它上升；第28层方向又相反。空替换的变化为零。这说明我们可以测到有方向的内部计算影响。但这些正负号还没有安全或危险的含义。必须结合动作在环境中的后果，才能判断哪一项有决策价值。',seconds:50,sources:[S.parts]},
 {title:'内部更像 Teacher，未选出最高执行成功数',subtitle:'同起点、同容量附加参数、32次更新；经验字节尚未匹配',kind:'table',
  table:[['经验形式','留出 KL 降幅','开发执行成功','相对基线新增失败'],['动作标签','8.9%','5/6','1'],['候选概率','44.8%','6/6','0'],['最后层向量','23.2%','6/6','0'],['概率与向量','80.5%','5/6','1']],widths:[350,270,250,290],
  caption:'Teacher与基线均为5/6。六个共享初态中，6/6仅多救回一个初态；对齐检查与执行使用不同任务状态。',
  takeaway:'当前的平均内部相似度，还不足以替代任务表现。',
  notes:'这一比较进一步解释为什么我要转向决策相关的经验。四种Student使用相同起点、相同参数容量和更新次数。概率加向量的形式，让内部KL下降最多，约80.5%，但开发执行只有5/6。概率和向量两组分别为6/6。这个小样本还不能证明哪一组稳定更好，但至少说明，仅用当前的平均对齐指标挑选形式，会挑不到本轮最高的执行成功数。需要注意，对齐和执行使用不同任务状态，经验字节也没有控制相等，所以这里提出的是研究动机，而非因果结论。',seconds:55,sources:[S.audit]},
 {title:'经验应当保留不同动作的后果差异',subtitle:'Q(a) 表示执行动作a后，在固定后续控制方式下的预期代价，数值越小越好',kind:'table',
  table:[['经历对应的条件','继续的代价','重新对齐的代价','较优动作'],['正常','0.00','0.17','继续'],['对齐故障','1.00','0.21','重新对齐']],widths:[350,230,300,280],
  caption:'说明来自受控toy的预设损失表，含失败与额外行动成本；不是机器人实测损失。历史配对可使当前可见信息相同。',
  takeaway:'若压缩把需要不同动作的历史合并，决策器就失去了必要的区分。',
  notes:'我把经验的价值具体化为不同动作的后果。这里Q不是模型给动作的概率，而是环境中的预期代价，越小越好。受控toy里，正常情况下继续的代价是零，而出现对齐故障后，继续的代价变成一，重新对齐反而更好。如果过去步骤的顺序或对象归属被压缩掉，两段当前看起来相同的经历可能被合并，但它们需要不同动作。因此，我希望保留的结构，是能够改变动作优劣关系的历史条件，而不是完整重建所有观察。这些数值来自toy设定，不能当作机器人实验成本。',seconds:55,sources:[S.prop]},
 {title:'把表示误差，转成可解释的决策误差目标',subtitle:'在同一状态、同一任务、同一候选集合和固定后续控制方式下比较',kind:'bound',
  takeaway:'下一步的关键：怎样在有限字节预算下，学习并保留动作后果的必要区分。',
  notes:'这给出一个简单的理论目标。真实动作代价是Q，压缩记忆估计的代价是Qm。如果每个候选的估计误差都不超过e，按照Qm选择的动作，相比当前候选中真正最好的动作，额外代价最多是2e。理由是选择前后各付出一次估计误差。这是标准的估计误差推理，本身不是我的创新。真正需要研究的是：什么历史关系能使这种误差在新组合上保持小，什么压缩会让它变大，以及怎样在相同预算下学习这种表示。这个界只针对规定的候选集合与后续控制方式，不是任意机器人策略的全局保证。',seconds:50,sources:['https://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf','https://proceedings.mlr.press/v97/gelada19a.html']},
 {title:'受控历史配对支持对象与顺序的决策价值',subtitle:'相反结果的两例具有相同当前可见信息；三个种子，准确率均值与标准差',kind:'table',
  table:[['经验表示','顺序配对','对象绑定配对'],['当前观测 MLP','50.0 ± 0.0%','50.0 ± 0.0%'],['不记录对象的事件集合','50.0 ± 0.0%','50.0 ± 0.0%'],['记录对象的事件集合','50.0 ± 0.0%','76.0 ± 9.3%'],['GRU序列模型','73.3 ± 9.9%','71.6 ± 10.1%'],['记录对象的路径过滤器','92.8 ± 0.3%','92.5 ± 0.7%']],widths:[560,300,300],font:24,tableHeight:342,
  caption:'toy共同使用训练标注，路径过滤器使用预设结构。结果支持条件信息保留，不证明图普遍优于序列模型。',
  takeaway:'机器人主实验还需要同来源、同预算的关系删除与恢复比较。',
  notes:'受控实验先检验这种信息丢失是否真的影响判断。对同一组事件只改顺序，或者只改它们属于哪个对象，使两个配对结果相反。没有保留这些区分的表示停留在50%，这与相同输入不能区分相反标签的推理一致。记录对象的路径过滤器在两类配对上约为92.8%和92.5%。但这个模型使用预设状态结构，所有方法也共享训练标注。因此，这一步说明对象和顺序在指定条件下有决策价值，尚不能推广成图结构普遍更好。下一步要在机器人和相同字节预算下检验。',seconds:55,sources:[S.toy,S.prop]},
 {title:'中间执行步骤要在未见组合上检验',subtitle:'下列划分仅为设计示例，正式目标需要先验证可行性；尚未完成这组机器人实验',kind:'composition',
  takeaway:'比较最终结果、无序步骤、绑定对象的有序步骤，才能识别关系本身的收益。',
  notes:'第二个研究问题需要一个新的对照。中间步骤是抓取、移动、释放等多个时刻，不是一次命令的七个动作分量。训练中让对象和放置关系都出现过，但保留一些组合只用于测试，例如训练见过A放左边和B放右边，测试A放右边和B放左边。正式实验会包含更多因素，并先确认任务可行。三种记忆来自相同经历，分别保存最终结果、无序步骤，以及保留对象和顺序的步骤。若第三种在未见组合上更好，且只删除相应关系会损害依赖它的任务，才支持中间步骤通过可复用结构帮助组合泛化。',seconds:55,sources:[`${ROOT}/proposal/proposal.tex`]},
 {title:'成功筛选已经让一个任务失去全部经验',subtitle:'18条原始轨迹，六个任务各3条；这里只测到一次筛选造成的覆盖变化',kind:'filter',
  table:[['任务','0','1','2','3','4','5'],['原轨迹数','3','3','3','3','3','3'],['成功数','2','3','3','3','0','3'],['保留后占比','2/14','3/14','3/14','3/14','0','3/14']],widths:[260,150,150,150,150,150,150],
  takeaway:'多轮能力是否因此退化，需要每轮新采集数据，而非重复训练同一份历史。',
  notes:'第三个问题来自训练数据的选择。六个任务原本各占六分之一，但其中一个任务三次全部失败。如果只保留成功，它的份额就归零。这不是推测，而是这18条轨迹的直接计数。一般地，保留后的任务比例等于原比例乘以通过率，再做归一化。如果下一轮继续按这个比例采样，而困难任务通过率持续偏低，它的相对份额就可能继续下降。但现有两轮优化复用了固定历史，没有重新生成数据，所以还不能声称已经测到多轮放大或能力退化。任务重新均匀采样也可能阻止这种递推。',seconds:55,sources:[S.filter]},
 {title:'内部信号的作用，需要超过随机改变的收益',subtitle:'训练轨迹的成功与失败均值差提供候选方向；相同幅度规则的随机方向作为对照',kind:'table',
  table:[['处理','成功 / 六初态','救回失败','新增失败'],['原始基线','5/6','—','—'],['削减候选方向','5/6','1','1'],['随机方向','5/6','1','1']],widths:[440,280,220,220],
  caption:'六个共享初态、两个任务，随机方向只有一个。候选方向与随机方向直接比较为1胜1负。',
  takeaway:'下一步删除记忆中的对象、顺序或后果信息，并设置等字节无关信息删除对照。',
  notes:'为了防止把任何内部改变带来的探索收益，当成找到了特定有用信号，我做了随机方向对照。候选方向和随机方向都达到5/6，也都是救回一次失败、造成一次新增失败。当前没有证据说明这个候选方向更好。因此后续需要更明确的干预：删去某类关系是否只损害依赖它的任务，恢复关系是否救回，同时与删除等字节无关信息比较。这样才能检验发现的量是不是有决策作用，而不只是与失败相关。',seconds:45,sources:[S.audit]},
 {title:'拟研究：任务条件下经验表示的决策保真度',subtitle:'决策保真度：压缩后仍能保持正确行动所需的区分，而不是还原所有观察',kind:'table',
  table:[['研究组成','具体问题与候选做法'],['科学问题','旧任务中易被删掉的历史关系，何时决定新组合中的正确动作？'],['测量目标','动作后果估计误差、错误动作选择，以及关键关系的保留率'],['候选方法','从配对分支后果学习紧凑记忆，保留对象与步骤关系，并维护困难任务覆盖'],['可证伪预测','删除关键关系应产生特定损害；恢复关系应在独立任务中恢复收益']],widths:[300,860],font:25,
  caption:'这是待研究的方法路线，不是已验证的新算法。动作后果表示与价值保持的思想已有研究。',
  takeaway:'把“寻找未知耦合”具体化为：关系保留、动作选择与实际代价之间的可检验联系。',
  notes:'这里把我的研究主张收窄。我要研究的是任务条件下经验表示的决策保真度：压缩之后，它是否仍保留了正确选择所需的区分。更具体的未知问题是：旧任务里很少出现、容易被压缩或成功筛选删除的关系，会不会在新任务组合中决定正确动作？我要检验关系保留程度、动作后果估计误差，以及新任务实际代价之间是否存在稳定对应。拟采用的路线是从同状态动作分支获得后果标签，再学习有限预算记忆，并用关系删除和恢复检验作用。这个思路中的价值保持和状态抽象已有研究，所以我不能把一般概念或刚才的2e界当新贡献。',seconds:55,sources:['https://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf','https://proceedings.mlr.press/v97/gelada19a.html']},
 {title:'完整研究贡献需要同一条理论与实证证据链',subtitle:'当前是先导证据；研究深度来自解释、可学习方法与独立验证的结合',kind:'table',
  table:[['层次','需要形成的贡献','不能被什么替代'],['理论','明确哪些历史差异不能合并，并给出预算或估计误差的适用条件','仅重写softmax或链式法则'],['方法','从可见经历学习并压缩动作后果关系，避免依赖测试时未来标签','人工命名故障或只展示聚类图'],['验证','跨模型、任务组合与随机种子检验，并报告伤害、失败和计算量','一次成功或内部指标下降']],widths:[180,610,370],font:25,
  caption:'已有理论研究状态抽象和后果预测；这里拟研究历史关系在有限记忆、新组合与筛选中的保留条件。',
  takeaway:'目标是可重复的表示学习发现与方法贡献，期刊层级仍取决于研究完成后的证据。',
  notes:'如果要把它推进成有分量的长期研究，需要理论、方法和实验回答同一个问题。理论明确什么条件下不能合并历史，以及误差怎样限制决策。方法要从实际可见经历学习，而不是把仿真器真实规则或测试未来标签直接交给系统。实验则需要跨模型、任务组合和种子，证明同预算收益不是选择数据或增加计算造成的。TPAMI是研究目标，不是现有结果已经达到的结论。我希望将贡献做成一种有条件保证、可学习并可验证的经验表示方法，而不是增加几个耦合指标。',seconds:55,sources:['https://www.computer.org/digital-library/journals/tp/cfp-ieee-pattern-analysis-machine-intelligence','https://proceedings.mlr.press/v97/gelada19a.html']},
 {title:'三个研究问题可共用一套有明确划分的数据',subtitle:'整段经历及其分支保持同组；各单独因素在训练出现，保留新组合做独立评价',kind:'table',
  table:[['问题','固定条件','决定性比较'],['压缩保留结构','同来源，32 / 128 / 512 KiB','普通摘要、原始样本、序列与关系记忆；删除和恢复关键关系'],['步骤改善新组合','同经历、预算与可比计算','最终结果、无序步骤、有序且绑定对象的步骤'],['筛选放大失衡','每轮新采集，独立固定评价','全量、仅成功、覆盖约束；同时测任务份额和逐类能力']],widths:[260,360,540],font:25,
  caption:'同时记录完成成本、误报、恢复成功和新增伤害。开发集用于选择规则，最终确认前冻结方案。',
  takeaway:'组合泛化、筛选效应和记忆价值，最终都由独立任务上的决策结果判断。',
  notes:'下一步不是继续在同六个初态上反复寻找正结果，而是建立一套能同时回答三个问题的数据。固定经历来源和字节预算，比较压缩表示；固定同一批经历，比较是否保存中间步骤及其关系；每轮重新采集，比较成功筛选与保持任务覆盖的策略。所有方法都在同一组独立新组合任务上评价。除了成功率，还要记录代价、误报和新增伤害。这样三项问题可以复用轨迹，但每项都有清楚的控制条件，也不会把重复测量当成新的独立样本。',seconds:55,sources:[`${ROOT}/proposal/proposal.tex`,`${ROOT}/robot_coupling_lab/PROTOCOL_zh.md`]},
 {title:'核心主张与机器人自我改进的检验',subtitle:'相同预算下，保留会改变正确恢复动作的关系，能否改善未见任务组合的表现？',kind:'table',
  table:[['阶段','记忆与行为之间的可测联系'],['形成经验','保留任务条件、对象、过去步骤与动作后果'],['使用经验','只读取当前及过去信息，预测可选动作的结果并行动'],['更新与验证','把新成功与失败写回记忆；冻结后评价下一轮独立任务收益']],widths:[280,880],font:27,
  caption:'先固定基础控制器检验记忆价值，再单独研究参数训练；同时报告简单摘要或序列模型已足够的条件。',
  takeaway:'希望发现的是：哪些历史关系必须保留，以及它们何时真正改善后续决策。',
  notes:'最后，我的核心主张是：在相同预算下，保留会改变正确恢复动作的关系，可能比单纯保留表面相似性更能支持新任务。当前实验已经建立输入条件、内部选择与环境结果之间的局部联系，也出现了成功筛选丢失任务覆盖的直接现象。但完整自我改进尚未实现。后续先固定基础控制器，学习有限记忆，在新任务中利用它预测候选后果，执行后把成功和失败都写回，再冻结评价下一轮。如果保留关系的方法没有超过简单摘要或序列模型，我也会解释哪些条件下简单方法已经足够。',seconds:55,sources:[`${ROOT}/proposal/proposal.tex`,S.audit]},
 {title:'附录：后果估计误差与选择代价的关系',subtitle:'基础引理，非本项目新定理；同一候选集合、固定后续控制方式',kind:'proof',takeaway:'需要新增的研究在于：误差何时受记忆预算、历史关系与新组合影响。',
  notes:'若老师追问2e怎么得到：设a*是真实代价最小的候选，am是记忆估计代价最小的候选。每个候选误差不超过e，因此Q(am)不超过Qm(am)+e。因为am使估计代价最小，Qm(am)不超过Qm(a*)。再用一次误差界，Qm(a*)不超过Q(a*)+e。三项相接得到Q(am)不超过Q(a*)+2e。该结论只控制当前候选和给定后续策略，不保证候选集合一定有可恢复动作，也不直接保证任意多步规划。',seconds:40,sources:['https://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf']},
 {title:'附录：真实动作后果给分数变化标出方向',subtitle:'恢复同一检查点，只替换第一条完整命令，其后原策略继续最多180步',kind:'table',
  table:[['候选动作','集合内概率','该次分支结果'],['贪心动作','0.45674','成功'],['模型采样动作','0.54326','失败'],['翻转夹爪','约 0.00000006','成功']],widths:[420,320,420],font:27,
  caption:'R为候选集合内的期望风险。固定风险时，分数导数为p(i)×[r(i)−R]。结果来自一次运行，不是总体风险估计。',
  takeaway:'另一个检查点三个候选都失败，重排这些候选的概率无法恢复任务。',
  notes:'这里不能把集合内的概率当成原策略实际失败率。原策略在这个例子本来采用成功的贪心动作。离线用未来分支结果重加权，只是在三个候选之间得到一个理想比较，尚未形成在线系统。真正可部署的系统必须从当前和过去信息预测后果，并在候选中存在改善动作。',seconds:40,sources:[S.branch]},
 {title:'附录：位置响应仍需精度与幅度检查',subtitle:'同一图像与动作前缀，物体世界坐标x分别移动正负2毫米',kind:'table',
  table:[['初态','BF16交互量 / 米','32位交互量 / 米','结论范围'],['0','31.25','65.42','有任务条件下的不同响应'],['1','156.25','53.74','大小对运算精度敏感'],['2','31.25','-4.12','方向尚不稳定']],widths:[120,300,300,440],font:27,
  caption:'重复相同指令的分数差均为0。32位只检查计算，没有重新运行六条物理执行，且由已加载权重转为32位。',
  takeaway:'整体指令效应存在，不等于已经获得稳定的物理位置导数。',
  notes:'如果老师问前面的导数是否已经被精确验证，要区分代数公式和实际测量。公式在相应线性读出和可微条件下成立。这里测量的是有限位置差，不是对完整物理渲染过程直接求导，而且初态2在两种运算精度下变号。因此尚需精度、位移幅度和更多状态的稳定性检查。世界坐标x变化和按相机视角评价的左右位置，也需要保持坐标含义清楚。',seconds:40,sources:[S.side]},
 {title:'附录：已有基础与需要界定的新增贡献',subtitle:'相关工作定位，尚非完整新颖性综述',kind:'table',
  table:[['已有方向','已有研究内容','本项目需要进一步回答'],['状态抽象与DeepMDP','保留价值、奖励或状态演化相关信息','历史、任务条件和有限经验记忆中的决策混淆'],['知识蒸馏','用候选概率传递模型知识','内部对齐何时对应机器人实际收益'],['A-MEM','组织与关联历史记忆','哪些关系在同预算新组合中具有必要价值'],['STaR','迭代学习得到正确答案的推理样本','筛选何时改变任务覆盖并影响后续能力']],widths:[300,390,470],font:24,tableHeight:342,
  caption:'数学恒等式、已有价值保持思想或单独建图均不足以构成新增贡献。需要明确问题边界、方法差异与独立证据。',
  takeaway:'高水平研究的目标是形成新的解释与方法，并清楚说明适用条件。',
  notes:'已有工作已覆盖状态抽象、后果相关表示、知识蒸馏、关联记忆和正确样本迭代。因此不能声称这些一般思想是首次提出。我希望聚焦历史条件、有限记忆预算、新组合和筛选偏移交汇处的具体问题，并通过可控配对、理论条件和跨模型验证形成新增贡献。是否达到TPAMI需要由研究完成后的新颖性、深度和证据决定，不能预先保证。',seconds:40,sources:['https://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf','https://proceedings.mlr.press/v97/gelada19a.html','https://arxiv.org/abs/1503.02531','https://arxiv.org/abs/2502.12110','https://arxiv.org/abs/2203.14465']}
];

function text(slide,name,value,x,y,w,h,size=27,color=COLORS.ink,bold=false){
 const shape=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 shape.text=value;shape.text.style={fontSize:size,typeface:FONT,color,bold,wrap:'square',autoFit:'none',insets:0,verticalAlignment:'top'};return shape;
}
function table(slide,values,{top=190,height=300,widths,font=26}={}){
 const rows=values.length,cols=values[0].length;
 const t=slide.tables.add({rows,columns:cols,left:60,top,width:1160,height,values,columnWidths:widths??Array(cols).fill(1160/cols)});
 t.styleOptions={headerRow:true,bandedRows:false};t.borders.assign({style:'solid',fill:COLORS.line,width:.65});
 for(let r=0;r<rows;r++){
  t.rows[r].height=height/rows;
  for(let c=0;c<cols;c++){
   const cell=t.getCell(r,c);cell.fill=r===0?COLORS.ink:COLORS.white;
   cell.text.style={fontSize:font,typeface:FONT,color:r===0?COLORS.white:COLORS.ink,bold:r===0,alignment:'left',verticalAlignment:'middle',autoFit:'none',wrap:'square',insets:{left:13,right:13,top:4,bottom:4}};
  }
 }
 return t;
}
export function build(presentation){
 presentation.slides.keep([]);presentation.theme.defaultFont=FONT;
 const ids=[];
 for(let i=0;i<SLIDES.length;i++){
  const d=SLIDES[i],s=presentation.slides.add({width:1280,height:720});ids.push(s.id);s.background.fill=COLORS.white;
  text(s,'slide-title',d.title,60,35,1160,62,42,COLORS.ink,true);
  text(s,'slide-subtitle',d.subtitle,60,109,1160,72,25,COLORS.muted);
  if(d.kind==='bridge'){
   table(s,d.table,{top:210,height:272,widths:[580,580],font:29});
   text(s,'bridge-question','“模型有反应”之后，还需要检验“这种反应有用”。',60,516,1160,60,31,COLORS.ink,true);
  }else if(d.kind==='bound'){
   table(s,[['量','具体含义'],['Q(a)','动作a在环境中的真实预期代价'],['Qm(a)','压缩记忆对相同动作后果的估计']],{top:190,height:210,widths:[250,910],font:28});
   text(s,'bound-condition','若每个候选都满足  |Qm(a) − Q(a)| ≤ e',60,429,1160,48,32);
   text(s,'bound-result','选错动作的额外代价 ≤ 2e',60,490,1160,56,38,COLORS.teal,true);
   text(s,'bound-scope','相对于同一候选集合中的真实最优动作；标准误差推理，非本项目新定理。',60,554,1160,40,23,COLORS.muted);
  }else if(d.kind==='proof'){
   text(s,'proof-notation','am：记忆估计最好的动作；a*：当前候选中真正最好的动作',60,186,1160,62,28);
   table(s,[['理由','不等式'],['第一次估计误差','Q(am) ≤ Qm(am) + e'],['am使估计代价最小','Qm(am) ≤ Qm(a*)'],['第二次估计误差','Qm(a*) ≤ Q(a*) + e']],{top:264,height:275,widths:[490,670],font:29});
   text(s,'proof-result','所以  Q(am) − Q(a*) ≤ 2e',60,555,1160,48,34,COLORS.teal,true);
  }else if(d.kind==='composition'){
   table(s,[['划分示例','组合一','组合二'],['训练中出现','物体A放左侧','物体B放右侧'],['独立新组合','物体A放右侧','物体B放左侧']],{top:184,height:180,widths:[300,430,430],font:27});
   table(s,[['经验比较','保持相同的条件'],['仅最终结果','经历来源、存储字节、模型与可比计算'],['中间步骤的无序集合','事件证据相同，但不给先后关系'],['有序且绑定对象的步骤','检查对象和顺序是否带来独立收益']],{top:382,height:220,widths:[440,720],font:25});
  }else if(d.kind==='filter'){
   table(s,d.table,{top:186,height:266,widths:d.widths,font:27});
   text(s,'filter-formula','保留后比例 ∝ 原任务比例 × 通过率',60,482,1160,55,34,COLORS.ink,true);
   text(s,'filter-evidence','任务4的经验份额从16.7%降到0%；平衡剩余成功样本无法补回缺失经验。',60,548,1160,52,25,COLORS.muted);
  }else{
   const ht=d.tableHeight??340;
   table(s,d.table,{top:186,height:ht,widths:d.widths,font:d.font??26});
   if(d.caption)text(s,'evidence-caption',d.caption,60,186+ht+14,1160,65,23,COLORS.muted);
  }
  text(s,'slide-takeaway',d.takeaway,60,612,1160,64,26,COLORS.teal,true);
  text(s,'page-counter',i<14?`续讲 ${i+1} / 14`:`备用 ${i-13} / 4`,60,688,230,22,16,COLORS.muted);
  text(s,'course-label','Representation Learning and Self-Improvement in Language Models',400,688,820,22,16,COLORS.muted);
  s.speakerNotes.text=`第${i+1}页：${d.title}\n建议时长：${d.seconds}秒\n\n逐字讲稿\n${d.notes}\n\n本页一句话\n${d.takeaway}\n\n证据与引用\n${d.sources.join('\n')||'衔接用户已经完成的计算链及导数推导。'}`;
 }
 return {slideIds:ids,slideCount:SLIDES.length,nativeTableSlides:SLIDES.map((_,i)=>i+1),font:FONT};
}

export function scriptMarkdown(){
 const intro='# 后半场逐页讲稿\n\n衔接位置：已经讲完 s_t 至 u_t、s_(t+1) 的计算链，以及物理变化影响动作对数概率比的链式推导。无需重讲开头。\n\n## 现在就可以说的转场\n\n“前面的式子说明，物理变化会怎样改变两个动作的相对偏好。接下来我想问，这种变化是否有利于任务，以及压缩经验时应该保留什么，才能让下一次选择更好。”\n\n正文为第1至14页，约12分钟。第15至18页为被追问时使用的备用页。\n\n';
 return intro+SLIDES.map((d,i)=>`## 第${i+1}页　${d.title}${i>=14?'（备用）':''}\n\n建议时长：${d.seconds}秒。\n\n${d.notes}\n\n**本页落点：**${d.takeaway}\n\n**接下一页：**${i===13?'正文到此结束，备用页用于问答。':i===SLIDES.length-1?'根据提问回到相应研究问题。':SLIDES[i+1].title+'。'}\n\n<details><summary>证据与引用</summary>\n\n${d.sources.map(x=>'- '+x).join('\n')||'衔接已讲内容。'}\n\n</details>\n`).join('\n');
}
