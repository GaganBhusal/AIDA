# How our sign language system works

## What did we actually build?

One task asks the model to write the meaning of a continuous sequence. The other asks it to identify one isolated sign.

> Invented example
> Intended sentence • Put the keys in the drawer.
> Incomplete answer • Put the keys away.

The action is clear but the destination is missing. The model can get partial credit despite losing important information.

**Track 1 asks for a whole sentence.** The computer has to decide how many words to write, which words to choose and how they fit together. There were 50 such questions on the final test.

**Track 2 asks for one label.** The computer can look back at named examples and find which movement looks most similar. There were 124 of these questions.

We called our combined submission **Cross**. Think of two people sitting an exam. One answers all 50 sentence questions. The other answers all 124 single-sign questions. We put their answers on the same sheet. That is how we made the file that scored 0.20539.

## What does the computer see?

Suppose you pause a video of someone waving. Put a dot on their wrist, another on the tip of their index finger and another on their shoulder. Move forward one picture and put the dots on the same body parts again. Follow each dot and you can see movement without seeing the person’s clothes or the room.

That is roughly what the organizers gave us. One picture in time is called a **frame**. Each tracked dot is a **landmark**. Each dot has numbers describing its position across the picture, up or down, and in depth. The files ending in .npz are compressed collections of those numbers.

> A made-up example with just one dot
> First picture • Wrist is 10 units from the left.
> Next picture • Wrist is 14 units from the left.
> Last picture • Wrist is 19 units from the left.

The wrist moved right by 4 units and then by 5. But that alone cannot tell us what the person signed. Did the fingers close? Did the other hand move? Did the person simply lean sideways? That is why we follow several body parts together.

**What data did we have to learn from?** We had 281 clips paired with sentences and 1,737 clips paired with single labels. For those clips, the organizers supplied the answers. For the 174 final questions, they supplied the dots and kept the answers hidden.

## Why did we throw away so many dots?

Each picture started with 543 points. Of those, 468 described the face. If we fed every point into a small model, it would have to spend some of its limited training examples learning which of those hundreds of measurements mattered.

We first selected 80 points. Here is what we wanted each group to tell us.

**42 on the hands.** Is a finger bent or straight? Are the thumb and index finger touching? Is the hand open? Two movements can follow the same path and still have very different hand shapes.

**8 on the body.** We kept both shoulders, elbows, wrists and hips. These tell us where the hands are relative to the body. Yes, the knees, ankles and feet were removed. The hips stayed.

**20 around the lips and 10 around the eyes, eyebrows and nose.** Mouth movement can provide clues for a sentence. Points around the eyes also help us work out which way the person is facing. Our final single-sign model leaves out the extra mouth-movement measurements.

> Why keep two descriptions of a hand?
> Put your open hand beside your forehead. Now move it to your chest without changing your fingers.
> The hand shape stayed the same. Its position on your body changed. Our system keeps both facts.

The 80 points are the starting selection. We turn them into useful measurements such as finger bends and distances. That is why the number of measurements a model receives can be larger than 80.

## The problem we nearly missed

Picture drawing a stick figure on paper. Give a second person the drawing tilted away from them. They see the same gesture, but “up” and “toward me” no longer look the same. Something similar appeared to be happening between our practice files and the final files.

**How could we notice without knowing the answers?** We had two estimates of the same wrist. One came from the hand dots and one from the arm dots. If you draw the two sets on top of each other, the base of the hand should be near the end of the arm.

We flagged a large gap when the two wrist positions were farther apart on the picture than 35% of the person’s shoulder width. We checked every time both estimates were available.

> Out of every 100 visible wrist pairs, approximately
> Practice sentences • Fewer than 1 had a large gap.
> Hidden sentences • Almost 100 had a large gap.
> Hidden sentences after correction • About 1 had a large gap.

**What did we do?** For each clip we used the direction of the wrist differences, the movement of the hands and the lines across the shoulders and eyes to work out a consistent viewing direction. We turned the whole set of dots together. We did not move each finger separately to force a match.

This is called **alignment**. We saw a difference in the coordinates. We cannot tell from the files alone exactly why that difference arose. The next page explains how we checked whether fixing it actually helped.

## How did we know the fix helped?

The wrist check has a weakness. We used wrists to decide how to turn the dots, then measured whether the wrists lined up. Of course the picture might look better. The real question was whether the computer could now give better answers.

We took practice clips for which we knew the correct answers. We kept those clips out of training. Then we artificially changed the viewing direction, size and position and added a little noise. We asked the same earlier system to answer again.

> Same questions, same answers to check against
> Original clips • 0.20029
> After we disturbed the coordinates • 0.06884
> After we corrected the disturbed clips • 0.19543

Imagine the same student taking an exam three times. First the paper is clear. Then the writing is distorted. Then we straighten it. The student gets close to the original result again. That is the kind of evidence we wanted.

**What we can say.** The earlier system was very sensitive to the way the dots were presented. Correcting the coordinates recovered most of the lost score in this experiment.

**What we cannot say.** We changed several other things before the best Kaggle upload. We do not know how much of the public increase came from this correction alone. The artificial changes also cannot perfectly recreate the hidden test.

## What else did we clean up?

Imagine two people signing the same thing. One stands near the camera. The other stands farther away and a little to the left. The first person’s hand may move twice as many picture units even if both make the same gesture.

> Made-up example of comparing sizes
> Person A • Hand moves 20 units. Shoulders are 40 units apart.
> Person B • Hand moves 10 units. Shoulders are 20 units apart.
> Both hands moved half a shoulder width.

We treated the middle of the shoulders as the center and used the distance between shoulders as a ruler. This is called **normalization**. We also reduced tiny shakes in the tracked dots and filled gaps when we had observations to work from. A hand missing for the whole clip stayed missing.

**Did we cut out people standing still?** Sometimes. First we removed leading and trailing footage where no hand was visible, provided we had enough detections. Then we checked for a hand that was visible but barely moving at either end.

The second rule required at least six quiet pictures. We kept three pictures for context and never cut more than one fifth from either end. We left pauses in the middle alone because holding a shape can be meaningful.

**How much was there to cut?** The extra rule shortened 18 of 50 final sentence clips and 10 of 124 final single-sign clips. On the single-sign test it removed less than 1% of the frames left after the first cut. Quiet edges existed, but most single-sign clips needed no extra cut.

## What does “training a model” mean?

A model is a set of calculations with adjustable numbers. At first those numbers are poor. During training the computer makes a guess, measures how wrong the guess was and adjusts the numbers a little. It repeats this with many small groups of examples.

Suppose two clips show the same sign at different speeds. We want the model to describe them in similar ways. When it gives them very different descriptions, that counts as an error. Training nudges it toward noticing what the clips have in common. Different signs also have to remain distinguishable.

**Where do we get extra examples?** We can slightly speed up a clip, rotate the view or briefly hide a few measurements while keeping the answer. This is called **augmentation**. If we change too much, we could damage a detail that distinguishes two signs.

> We tested two ways of making practice examples
> Make fresh changes while training • 0.15842
> Save four altered copies per clip in advance • 0.13706

Those are single-sign scores on the same two practice splits using an earlier model called BiLSTM. Both splits favored fresh changes. We kept using fresh variations. The test tells us about those four saved copies, not every possible way of saving examples.

**When does the learning stop?** When we make a submission, we load the saved numbers and use them to answer new questions. This is called **inference**. We can change how we choose an answer without teaching the model again.

## How do we recognize one sign?

Let’s start with the easier task to picture, Track 2. We had 1,737 examples covering 1,498 different labels. For 1,328 of those labels, we had exactly one example. Imagine learning to recognize someone’s handwriting after seeing them write each letter once.

Instead of expecting the computer to become an expert on each label separately, we taught it how to compare movements. We kept the labeled practice clips as a reference collection. The technical name for that collection is a **gallery**.

**First, describe the unknown clip.** We take 48 evenly spaced moments across the movement. The model looks at finger shape, hand location and how they change over nearby moments. It groups those 48 descriptions into 16 short parts, in order.

**Next, compare with examples that have names.** We make the same kind of description for each reference. For a label with several examples, its closest example represents it. We still allow labels with just one example to compete.

**Finally, compare two trained opinions.** We trained the same design twice, starting with different random numbers. We put their scores on comparable scales, average the scores for each label and choose the strongest one.

> Why combine scores?
> Two models may favor different signs. Comparing the margins helps resolve ties.

## Why does signing speed matter?

Tap a table, raise your hand and then close your fingers. Ask a friend to copy you but spend twice as long raising their hand. If we compare you both at exactly the same second, your fingers might already be closed while your friend’s hand is still rising.

> A made-up example with four moments each
> Example A • Start → Raise → Close → Close
> Example B • Start → Raise → Raise → Close
> At moment three, the same action looks different.

Our comparison can match the “raise” part of A to both “raise” moments in B. Then it can match the closed hands. It can wait on one side while moving forward on the other. It cannot go backward and pretend the person closed their hand before raising it.

This way of comparing two sequences is called **dynamic time warping**, or **DTW**. We limit how far the comparison can stretch so it cannot freely rearrange a movement.

**Did it help?** We kept the same earlier model and the same cropped practice clips. Comparing matching time positions scored 0.18428. Allowing flexible timing scored 0.21307. This comparison is for Track 2 alone.

**Why did we also try it during training?** We wondered whether giving the model extra practice matching speeds would help. With the same final matching rule, the combined score went from 0.20270 to 0.19993. That was a small decline. Cross uses DTW when answering the single-sign question and leaves out that extra training exercise.

## Why can’t we translate one sign at a time?

It sounds reasonable to recognize the first sign, look it up, recognize the next one and join the words. We tried using the single-sign dictionary to help. Two problems came up immediately.

**We have no marked word boundaries.** Imagine listening to someone speaking a language you are learning. They finish a sentence and show you the written translation. You now know what the whole sentence means. You still have to work out which part of the sound went with which word. We faced that problem with movement.

**Our dictionary is incomplete.** Across all 281 training sentences we counted 697 different written words. Only 182 exactly matched names in the single-sign collection. Just 12 complete sentences had every word covered. Spelling and word forms affect this count. A missing exact match does not prove the concept is absent.

> Why length matters
> A two-word answer has too little room for three distinct words in a reference.

We cannot tell from the final text alone whether the model missed the movement, chose the wrong length or gave another word too little support. The example shows why the number of words matters.

**What changed in our approach?** We gave sentence translation its own model. It learns from complete signed sentences. It also practises on short sequences we make from single signs. The final translator does not ask the single-sign model to translate every movement for it.

## How did we teach it where words might go?

Imagine teaching someone to divide a long movement into parts. You have a few real sentences, but nobody marked the parts. You also have many short clips, each containing one named sign. What can you make from those?

We joined between two and seven short clips into practice sequences. Because we did the joining, we knew exactly where each original clip ended. In a typical training group we used 32 real sentence examples and 16 of these made-up sequences.

> Suppose we join three clips for practice
> First sign • Pictures 1 to 20
> Second sign • Pictures 21 to 60
> Third sign • Pictures 61 to 90
> Splitting into three equal parts would cut through the second sign at picture 30.

The translator learns a running estimate of how far it has progressed through the sentence. It can advance slowly during a long sign and quickly during a short one. We called this the **learned clock**. It estimates progress. It does not produce verified word timestamps.

When choosing a word, the model gives more weight to the moments it thinks matter for that word. It can also check the surrounding movement. This weighting is what we mean by **attention**.

**Was the extra practice useful?** In one matched set of experiments, learning from sentences alone scored 0.13333. Adding the joined examples gave 0.13770. The recipe combining sentence, individual-sign and joined practice reached 0.14979. Joined clips are useful teaching aids, but the joins lack the natural transitions of fluent signing.

## How does it write the final sentence?

For each new sentence we take 96 moments along the clip. The model looks forward and backward through them. A movement near the end can help explain an earlier one. That is why the current system needs the complete recording.

**1. Try several sentence lengths.** We consider answers from 2 to 11 words. Duration, hand motion, lip motion and the number of bursts of movement offer clues. A long recording might contain several words or one slow movement, so duration alone cannot decide.

**2. Suggest words for each place.** Imagine trying a three-word answer. Which words fit the beginning, middle and end? For each position, each trained version can put forward up to 12 possible words and say how confident it is.

**3. Combine the suggestions.** We use four trained versions. Two use the earlier view of the clip and share one quarter of the vote. Two use the view with quiet edges trimmed and share three quarters. They vote on individual words before the sentence is chosen.

**4. Pick a length and a word sequence.** A length gets more support if the timing clues fit and the models have strong word suggestions. For that length, the computer also looks at which words appeared beside each other in real training sentences. It gives those pairs a small bonus and discourages repeating a word immediately.

> What improved in a direct comparison?
> Use one estimated length • 0.18261
> Consider several possible lengths • 0.18936

These are earlier Track 1 practice scores. The later Cross translator scored 0.18793 on the same regular folds. We accepted a slightly lower result there because it also performed well on other checks.

## Read the answers like a human

Only eight of 281 held-out sentences matched exactly. Some predictions preserved the action but lost important context. Others reversed the meaning while sharing words with the original sentence.

> Invented example
> Intended sentence • The meeting is today.
> Incorrect answer • The meeting is tomorrow.

Most words overlap, but the predicted date is wrong.

**This is the most important limitation to remember.** Our score measures how closely the answers resemble the reference text. It cannot guarantee that a human reader receives the right message. In 70 of 281 practice sentences, the model shared no word with the reference at all.

## What were all those model names?

An **architecture** is the design of the calculations used to read the dot movements. Imagine asking several people to study the same dance. One watches short movements, one watches the whole routine, another focuses on how joints move together. They may notice different things.

**BiLSTM and GRU.** These read a sequence while carrying a running memory. Our two-direction versions also read it backward. Think of changing your interpretation of the beginning of a sentence once you hear the ending.

**Transformer.** This lets a moment in the clip look directly at other moments for clues. For example, it could compare where a hand started with where it ended.

**QuartzNet.** This looks for short patterns in nearby moments. Several layers can combine small patterns into longer movements. **Squeezeformer** combines this kind of local pattern detection with the ability to compare distant moments.

**Region-aware ST-GCN.** This follows how connected body parts move together. Imagine watching a wrist while also checking what the elbow and shoulder are doing.

**Which one won?** Among our early uploads, BiLSTM with three alternative sentence paths scored 0.04410. The later motion-based submission reached 0.05398. Cross reached 0.20539 after we changed the inputs, training and answer selection. It does not simply average the five earlier models.

In the final system, the sentence reader combines nearby movement patterns with a two-direction GRU. The single-sign reader learns movement descriptions and compares them with labeled examples. You can explain the system accurately without memorizing every earlier name.

## What did we mean by testing on five folds?

Suppose you have 100 questions with answers. If you study all 100 and then take a test on those exact questions, a high mark might just mean you memorized them. We wanted to see how often the model could answer questions it had not trained on.

Divide the questions into five groups. Each group is a **fold**. Teach a fresh model using groups 2, 3, 4 and 5. Test it on group 1. Start again, this time keeping group 2 aside. Continue until each group has had one turn as the test. We average the five scores.

**One complication for single signs.** If we set aside the only clip for a sign, there is no example left to compare against. So the regular practice test rotated the 409 clips whose labels had multiple examples. The 1,328 one-example signs stayed in the reference collection as possible answers. This means the regular test covers only part of the challenge.

**A second complication is the person signing.** One person supplied 193 of our 281 sentences. A new clip from somebody the model already knows can be easier than a new clip from a stranger.

> Two different questions for the sentence model
> A new sentence clip on our regular splits • 0.18793
> A person kept out of both sources of training data • 0.05500

Keeping a person out also leaves less training material. Both changes can make the problem harder. The main lesson is that our regular practice score does not tell us how reliably we can understand an unfamiliar signer.

## How should I read 0.20539?

Kaggle gives each task half the total score. There are more single-sign questions, but they do not count for more overall. The easiest way to understand the calculation is to use our practice results, where we can see both parts.

**For sentences**, the scorer looks for matching groups of words, words in the right order even with gaps, and smaller pieces of words. If you see BLEU, ROUGE-L and chrF++ in our older charts, those are the names of these three checks. They contribute 40%, 30% and 30% of the sentence score.

**For single signs**, one part asks how many answers were right. We got 117 of 409 correct, about 29%. The other part checks each label separately. It punishes missing a sign and also using its name for the wrong clips. This helps prevent common labels from dominating. The two parts count for 40% and 60% respectively.

> Our own five-fold calculation
> Sentence score • 0.18793
> Single-sign score • 0.21917
> Add them • 0.40710
> Divide by two • 0.20355

The public Kaggle score was **0.20539**. That came from a different set of questions. Kaggle gave us the combined number. We do not know the separate hidden task scores from that number.

It does not mean that we translated 20.539% of sentences correctly. It also does not tell us the final ranking. About 30% of test rows determined the public score. The remaining roughly 70% determine the private standings.

## Why did we choose Cross?

We had an earlier system that wrote slightly better sentences on our regular practice tests. A newer system, trained with quiet edges removed, did better at naming single signs. We could keep the part that worked better for each job.

> Sentence practice scores • Higher is better
> Earlier sentence model • 0.18793
> New model trained on shorter clips • 0.18623
> We kept the earlier model for all 50 sentences.

> Single-sign practice scores • Higher is better
> Earlier flexible comparison • 0.21307
> New training and updated reference clips • 0.21917
> We used the newer model for all 124 single signs.

**How big was the latest improvement really?** Out of 409 single-sign practice questions, the newer model changed 34 answers. Four wrong answers became right. One right answer became wrong. The other 29 changed from one wrong label to another. Overall we gained three correct answers.

The combined practice score went from 0.20050 to 0.20355. That is a small gain. It might disappear on another group of clips. On one artificial camera test a different combination scored slightly higher.

**Why was the improvement on Kaggle so much bigger?** Our previous public best of 0.05398 came from a much earlier system. Many improvements happened before the next successful upload. Comparing those two uploads skips the intermediate work. We cannot credit the jump to those three extra correct answers or to trimming alone.

## What should I say during Q&A?

**“Explain your project in a minute.”**

We received moving body and hand points. We first checked that the points described movement consistently across recordings. We found a large disagreement between two ways of locating the wrist, so we corrected the viewing direction. We then treated sentences and individual signs differently.

For sentences, the model learns how quickly the movement progresses and considers several possible sentence lengths. For one sign, it compares the movement with named examples, allowing for different signing speeds. We tested the two parts separately and combined their answers in one submission.

**“What finding convinced you most?”**

When we deliberately disturbed the coordinates of known practice clips, the score fell from about 0.20 to 0.07. Correcting them brought it back to about 0.20. That was a much clearer effect than the small differences between our final combinations.

**“What did you try that did not help?”**

Saving four changed copies of each clip worked worse than making fresh changes during training. Flexible timing helped us compare single signs, but adding a special timing exercise during training did not improve our average.

**“Would you trust it to interpret a conversation?”**

No. It processes complete clips, struggles with unfamiliar signers and can reverse the meaning of a sentence. That is why we need to read actual answers as well as compare scores.
