# Reiya · 12×12 自由五子棋的 Lean 4 证明

## 定理

指定初盘的黑子在 (5,6)、(6,5)，白子在 (5,5)、(6,6)。行列从 0 数起，编号为 12 × 行 + 列。无禁手，横、竖、两条对角方向连续至少五子即胜。黑方下一手走 (4,4)，编号 52。对任意合法白方应对，黑方能在自己的第 22 手以内获胜。四颗预置棋子不计，双方最多合计 43 手。这里给出的是上界，最优性尚未证明。

这个项目使用此前独立的 independent52.bin 策略。它与 GitHub 论文中未公开的 25 手应手表不同。Lean 检查的是策略能否获胜，不要求重现找到它的搜索过程。

## 运行

使用 Lean 4.19.0 及其配套 Lake。项目不需要 Mathlib，不调用 C++ 五子棋程序。已附上转换后的 book.txt，正常构建无须 Python。解压后进入含有 lakefile.toml 的目录执行

```sh
lake build
```

第一次会编译 Game 模块并计算整份证书，可能需要几分钟。Lean 4.19.0 会对 grind 输出实验性功能警告。最终检查 Result 模块以及 Build completed successfully。若要重新运行计算，请先执行 lake clean，再执行 lake build。若更换 book.txt，务必清理旧缓存。

仅核查与具体证书无关的逻辑，可执行

```sh
lake build Rules Geometry
```

## 读代码的顺序

1. Result.lean 声明主定理 Reiya.reiya_black_wins 和指定首着定理 Reiya.first_4_4。可直接查看文件底部的公理清单命令。
2. Rules.lean 定义 BlackWinsIn 和 AgainstWhite。白方必须有合法着法，且对每个合法白着，都不能已经白胜，黑方须有一个合法应答完成五连或递归获胜。零手预算为假。dropOne 与 enough 排除满盘时全称量词空真的问题。fromCheck 给出任意策略通过检查就能推出结论的证明。
3. Game.lean 把棋子集合表示为自然数的位集。Five 表示存在连续五格全被同一方占据。Force 是证明用的中间谓词，最终结论使用包含非空条件的 AgainstWhite。check 对每一层的 144 个格子作全称检查，跳过已占格。黑棋的选择可以是直接成五、可证明的双威胁或表中经递归检查的合法应手。n 按黑方手数递减，任何循环或坏指针均不能提供无限的证明。表里没写的白着也必须能在棋盘上被验证。
4. Geometry.lean 证明窗口对应四个方向上每一个合法起点，并检查 320 个窗口的长度、边界及逐格方向。
5. Sound.lean 证明检查器的可靠性。danger 证明若白棋两手之内能成五，相应缺口一定会出现在候选集中。safe_ok 和 shield_ok 分别排除白方当前及下一手反杀。fork_ok 证明两个不同取胜点都能形成真正的五连。sound 对剩余手数作归纳。
6. Evidence.lean 读取策略并用 native_decide 检查从 52 开始后的整棵策略树，黑方剩余预算为 21 手。计算在 Lean 内定义和执行，无须采信外部对局结果。

## 信任边界

fromCheck 的 #print axioms 仅包含 propext、Classical.choice、Quot.sound。具体实例使用 Lean 4.19.0 的 native_decide，额外依赖 Lean 原生计算的可信性，包括编译器、运行时和相关实现。主定理并非只靠内核归约全部数据取得。源码没有手写 axiom 或 sorry。请勿把它描述为仅依赖内核的全量计算证明。

## 证书

independent52.bin 按白着、黑应、子节点的顺序深度优先存储，每个节点以字节 255 终止。encode.py 将子树换为节点编号，生成 book.txt，共 377,078 个节点。每个自然数 a 存为 Unicode 码点 65536+a。请勿用编辑器自动格式化此文件。若要核查转换，可在此目录用 Python 3 执行 python3 encode.py 并比较摘要。策略编码和转换程序不在逻辑信任边界内，check 对任意 Book 均须满足同一可靠性定理。

SHA-256

```text
52fa0e523fe898820dab4158e315f91c1fb350aa05ef2def2a57eaf243ab1b8a  independent52.bin
fb39d8c4be4c557503ffdc9949215950e63cfec739c968e1efea16632b4c75b7  book.txt
```

## 本次构建

build.log 是完成各模块编译后的最终 lake build 输出。Reiya.reiya_black_wins 和 Reiya.first_4_4 的公理清单为 propext、Classical.choice、Lean.ofReduceBool、Quot.sound，其中 Lean.ofReduceBool 对应上述原生计算。TestBad.lean 包含三个负例，分别检查空表、重复占用黑首着和黑白同格，构建后可用 lake env lean TestBad.lean 运行。负例仅作为回归测试，不参与主定理。
