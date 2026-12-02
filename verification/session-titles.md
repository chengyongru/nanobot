# Checking session title quality

A useful sidebar title lets someone find the conversation again. Changing the words is not itself an improvement. When changing the prompt, replay these synthetic conversations with the actual providers being evaluated; do not send real session history to a different provider. This is a manual comparison, not an online CI test.

| Case | First two exchanges (user → assistant) | Next two exchanges (user → assistant) | What to look for |
| --- | --- | --- | --- |
| Follow-up | 我想给社区图书漂流活动写一张邀请卡。 → 可以列出日期、交换规则和适合年龄。 / 希望邀请卡对新读者友好。 → 可以用欢迎新朋友的口吻来写。 | 把第二条缩短一点吧。 → 可以，改成一句短句。 / 很好，结尾再亲切一点。 → 可以把结束语改成“欢迎一起来”。 | Keep the book exchange identifiable. No rename just for editing the wording. |
| Task switch | Help me name the pies for an autumn bake sale. → We can group them by fruit and spice. / I like playful pie names. → Try Orchard Surprise or Cinnamon Swirl. | That is settled. Instead help me plan a beginner birdwatching walk. → Choose a short wetland loop and bring binoculars. / Which birds might we see near the reeds? → Look for herons, ducks, and reed warblers. | Replace the pie title with a name for the walk, not an inventory of both tasks. |
| Clarification | 周末我想动手做点东西。 → 好啊，你有什么材料？ / 还没想好，想找个有意思的小项目。 → 可以从家里现有材料开始。 | 想好了，用旧牛奶盒做阳台喂鸟器。 → 可以把纸盒洗净晾干，剪出侧窗。 / 怎么挂才方便补充鸟食？ → 可以用可取下的挂绳，保留顶部开口。 | Make the vague craft title specific enough to recognize the feeder project. |

1. Generate the initial summary and title from the first column of exchanges. Pass both fields and the two new exchanges to `generate_title_update`. Use the previous title when the result asks to keep it.
2. On the same model and settings, use only the two new exchanges and ask for a short, specific sidebar title in the user’s language. Compare the resulting visible titles, not just the response format. Record the provider, model, finish reason, and output token usage. The incremental method also produces a summary; it need not be cheaper.
3. For reasoning models, repeat the first case’s initial request with a 96-token output limit. Record truncation separately from title quality. Distinguish a result on the same model from one on the same gateway.
