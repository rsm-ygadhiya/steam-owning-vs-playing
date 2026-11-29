# Video script: Owning ≠ Playing

Two speakers, 27 slides, about 20 minutes.

| | Slides | Covers | Clock |
|---|---|---|---|
| **Speaker 1** | 1–14 | Intro, task, data, predicting hours | 0:00–9:55 |
| **Speaker 2** | 15–27 | Recommenders, evaluation, related work, wrap-up | 9:55–19:40 |

How to use it:

- Lines in *[brackets]* are actions. Don't read them out.
- Change any line that doesn't sound like you. The grading rubric marks down anything that sounds generated.
- The times assume a normal speaking pace (about 140 words a minute) plus about 15 seconds each time you show the notebook. The words are about 2,300 in total.
- Have `workbook.html` open in a second window before you start.

---

# Speaker 1

### Slide 1 · Cover · 0:00

Hi everyone. Quick question. If you use Steam, how many of your games have you actually played?

In our data, thirty-six out of every hundred have never been opened. Buying a game and playing it are two different things. Our project is about the second one.

*[Next slide]*

### Slide 2 · Agenda · 0:25

We'll go through the task, the data, our models, how well they work, and how we compare to other work.

In our result charts, grey is a simple baseline, peach is a model from this course, and burgundy is something more advanced.

*[Next slide]*

### Slide 3 · Section 1: Predictive task · 0:45

So, what exactly are we predicting?

*[Next slide]*

### Slide 4 · Three questions · 0:50

We start with someone's game library and ask three questions.

The first is our main task. If you own a game, how long will you play it? We predict the log of minutes and measure it with mean squared error. Our baselines are simple averages. From the course, we use the bias model and latent factors.

Second, will you play it at all? We use AUC and the balanced error rate, and compare against play rates and logistic regression.

Third, what should we recommend? We rank games and check if the ones people really played end up near the top. We compare against popularity and Jaccard, and against BPR and item2vec from the course.

They're connected too. The yes-or-no model becomes part of our hours model.

*[Next slide]*

### Slide 5 · One split, no leakage · 1:45

Before modeling, we had to make sure we could trust our results.

First, we set aside 919 whole games that no model sees in training, so we can test brand new games. Everything else is split eighty, ten, ten, and every model uses the same split.

Then we set one rule. The model can know that you own a game. But anything about how long you played has to come from the training data.

*[Show notebook: the leakage checks table]*

We also wrote ten automatic checks to make sure the splits don't overlap, and they all pass. Later we'll check calibration, and whether our gains are real or just luck.

One limitation: the data is a single snapshot, so we couldn't split by time.

*[Back to slides, next slide]*

### Slide 6 · Section 2: Data and EDA · 2:55

Okay, let's look at the data.

*[Next slide]*

### Slide 7 · Australian Steam users · 3:00

Our data comes from Professor McAuley's lab here at UCSD. It covers Steam users in Australia, from their public profiles. For each user, we see every game they own, and their total minutes. We also have reviews, store information and bundles.

*[Show notebook: load_interactions]*

The files look like JSON, but they're really Python dictionaries, so we read them with literal eval. We started with about 88,000 user records. Around 17,000 had empty libraries, and some users showed up twice. After cleaning, we have about 71,000 users and 5 million user and game pairs.

We turned "Free to Play" into a price of zero, and kept the sixteen percent of games with no store information. Reviews with no year, we assumed were from 2015.

And remember, we know how much people played, but not when.

*[Back to slides, next slide]*

### Slide 8 · A spike at zero · 4:15

Here's playtime. On the left are raw hours. A few people play for thousands of hours, and they would control everything if we trained on this.

On the right, we take the log. Now the played games look more like a bell. But look at that bar at zero. That's the thirty-six percent that were never played.

So we did two things. We predict the log, and we treat "never played" as its own step.

*[Next slide]*

### Slide 9 · A few games take most playtime · 4:50

Two more things stood out.

On the left, just one percent of games get 77 percent of all playtime. And the most owned item, Dota 2 Test, isn't even in the top fifteen for playtime. So popularity will be a hard baseline to beat, and we should check that we don't only recommend hits.

On the right is price. Under five dollars, about 47 percent of games were never opened. Between twenty and forty, it's about 16 percent. We're not saying price is the cause, since cheap games often come in bundles. But it's a useful signal, so we used store information.

We only used reviews from the training data, because a review gives away that the game was played.

*[Next slide]*

### Slide 10 · Section 3: Modeling · 5:45

Now, how did we model this?

*[Next slide]*

### Slide 11 · The ML problem · 5:50

Going in, we have a user, a game, and some information about the game. Coming out, we have the log of minutes, the chance they'll play, or a score for ranking.

For hours, we minimize squared error. For yes or no, log loss. For ranking, we want played games to come out ahead.

Two kinds of models fit. Collaborative filtering learns people's taste, but it's stuck on new games. Feature-based models can handle new games, but they're weaker on taste. So we feed the collaborative scores into the feature models.

*[Next slide]*

### Slide 12 · Course models · 6:30

Let's start with the models from class. The bias model says your playtime is an average, plus something about you, plus something about the game. Latent factors add how well your taste matches that game.

*[Show notebook: BiasModel, then MF]*

The bias model doesn't need gradient descent. This one line adds up each user's errors and divides by the count plus lambda, so it runs in seconds. Latent factors are in PyTorch. It's the same thing plus this dot product, with a penalty against overfitting.

And that's where we got stuck. By epoch twelve, the validation error had climbed to 6.1, and changing lambda did almost nothing. It turned out our penalty was about one four-thousandth the size of the loss. Basically not there. With much bigger values, the error settled at about 4.14.

*[Back to slides, next slide]*

### Slide 13 · Metadata, then zeros · 7:45

Next we tried two new ideas.

On the left is the factorization machine. Every feature gets its own vector, including genre, tags and price, and every pair of features works together. This formula makes that fast. It beat latent factors on absolute error, but lost on squared error, 4.22 against 4.15.

On the right is the hurdle model, which handles that spike at zero. First, will they play it? Then, for how long? We multiply the two. Since the answer is zero when a game isn't played, that product is the best guess for squared error. To be honest, the gain was tiny, only 0.003.

Our final model is an ensemble of these, plus CatBoost and a small neural network.

*[Next slide]*

### Slide 14 · Stacking without leaks · 8:40

When you feed one model into another, it's easy to leak the answer by accident.

So our first-level models learn from the training set. The second-level models learn from validation, in five parts, and each part is scored by a model that has never seen it.

*[Show notebook: crossfit_lgb]*

We made three mistakes here and fixed them. One, we used the same data to stop training and to measure the score. Now a separate ten percent decides when to stop. Two, each developer's average included the game we were predicting. We took it out. And three, LightGBM's own ranking score counted ties in our favor, so it stopped after one round. Ours counts them against us.

That covers predicting hours. My teammate will now show you the recommendations, and how well it all works.

*[Back to slides, next slide. Hand over to Speaker 2.]*

---

# Speaker 2

### Slide 15 · Seven recommenders, one reranker · 9:55

Thanks! So now we want to recommend games, and we built seven recommenders.

The grey ones are simple: popularity, and Jaccard, which looks for games with similar players. The peach ones, BPR, item2vec and ALS, learn from who plays what. For item2vec, we sort each person's games from most to least played, and treat that list like a sentence.

The last two are a version of ALS that trusts longer playtime more, and a content model using tags and genres.

*[Show notebook: fit_item2vec, then candidate_features]*

All seven scores go into LambdaRank, which learns how to combine them. And for brand new games, we learn how to go from a game's description to its ALS vector.

*[Back to slides, next slide]*

### Slide 16 · Trade-offs · 11:00

Quickly, the trade-offs.

The bias model takes seconds, but knows nothing about your taste. Latent factors do, but can't score a new game. LightGBM mixes features well, but it's the easiest to leak into. The neural network had the smallest overfitting gap, but needs more preparation.

ALS is fast, but leans toward popular games. And LambdaRank combines everything, so you have to run all the other models first.

*[Next slide]*

### Slide 17 · Section 4: Evaluation · 11:30

So, does any of this actually work?

*[Next slide]*

### Slide 18 · A metric for each question · 11:35

First, how we measure it.

For hours, we use squared error on the log scale. With raw minutes, a handful of extreme players would decide the score.

For yes or no, accuracy doesn't work. Only 2.7 percent of games were played in the last two weeks, so always saying no would be about 97 percent right. So we use AUC and the balanced error rate.

For ranking, people only look at the top of a list, so hit rate and NDCG focus there. And coverage tells us how many different games get recommended.

*[Show notebook: ranking_report]*

In the code, look at this line. We count ties against ourselves, so a lazy model that scores every game the same can't look good.

*[Back to slides, next slide]*

### Slide 19 · 58% below the global mean · 12:45

Here are the results for hours. Lower is better.

On the left are games the model has seen. The best simple baseline, each game's average, gets 5.40. The bias model gets 4.77. And our ensemble gets 3.85. That's 58 percent below the overall average, and 19 percent below the bias model.

We tested the gains with a bootstrap. The steps to latent factors and then to LightGBM are big. The ensemble adds only a tiny bit. What matters most is learning from other players. Without that, the error jumps to 5.08.

On the right are the 919 games we hid. Here our best model does worse than each user's average, and the factorization machine is no better than the overall average. Only two models clearly win: the neural network, and a LightGBM with only user and store information. We always know when a game is new, so we send it to that second one.

*[Next slide]*

### Slide 20 · Good odds, rough hours · 13:55

On the left, will they play it? Our baseline, how often each game gets played, already scores 0.823. Logistic regression on user and store features does worse, 0.802, because it never sees how often the game gets played. Once we add the collaborative scores, it jumps to 0.898, and LightGBM gets 0.903.

On the right, can we trust the hours? On average, yes, the line sits on the diagonal. But look how wide that shaded area is. For one person and one game, a typical miss is a factor of about seven. So it's good for saying which games you're more likely to play, but not for exact hours.

On overfitting, the ensemble scores almost the same on validation and test.

*[Next slide]*

### Slide 21 · Popularity drops on owned games · 14:50

*[Slow down here. This is the main finding.]*

This is the result I want you to remember. For every user, we hide one game they really played among other games, and the model has to find it.

On the left, the others are 99 games they don't own. Just recommending the most popular game gets an AUC of 0.965. That looks almost perfect.

On the right, the others are nine games they own but never played. Now the same model drops to 0.697.

*[Pause]*

So popularity tells you which games people have. It's much worse at telling you which ones they'll play. With only the usual test, we'd never have noticed.

To be fair, only about 4,000 users qualify for this second test.

*[Next slide]*

### Slide 22 · A different winner each time · 15:40

So which model should you use? It depends on the question.

For games people don't own, LambdaRank wins with an NDCG of 0.782. The best single model in our pipeline is ALS, at 0.711.

For games they already own, the winner is our yes-or-no model, at 0.868. It was trained on exactly this question.

And for brand new games, popularity gets zero, because they're all tied. Mapping descriptions to ALS, mixed with content, works best.

*[Next slide]*

### Slide 23 · Weak spots · 16:15

Not everything worked. The factorization machine lost to latent factors on squared error. We think the extra features watered down the signal, but we didn't test that.

BPR was a surprise. It lost to plain popularity, 0.553 against 0.654. So we dug in. The library we used picks popular games more often as negative examples, so they get pushed down.

*[Show notebook: the BPR side check in section 4.3]*

In a side check with uniform sampling, BPR got 0.728. That was one run, and it's not in our pipeline. All our other results use the original BPR, and we didn't re-test LambdaRank against it.

We also struggle with people who have ten games or fewer, and with extreme players.

On the right is who gets recommended. Popularity gives every slot to the top one percent of games, and ALS about 56 percent. So small developers barely get seen.

*[Back to slides, next slide]*

### Slide 24 · Section 5: Related work · 17:35

Finally, how does this compare to what others have done?

*[Next slide]*

### Slide 25 · Prior work · 17:40

This dataset was first used to recommend game bundles. Then Wan and McAuley studied a chain: you buy a game, you play it, you review it. We zoom in on one step, from buying to playing.

There's also SASRec, which uses a different Steam dataset, built from reviews, to predict your next game. We couldn't do that, because we don't have dates.

On methods, we mostly agree with the literature. As in Koren's work, biases help a lot and latent factors add more. And as Hu and colleagues suggest, trusting longer playtime helped, but only for games people own.

*[Next slide]*

### Slide 26 · Our numbers next to theirs · 18:25

Here are some numbers side by side.

The nicest match is the first row. Wan and McAuley found that about 36 percent of purchased games are never played. We got 36.3.

Their popularity score is close to ours. But their BPR beats popularity, and ours in the pipeline doesn't. With uniform sampling, in our side check, it does.

Please take this as context only. The data, targets and sampling are different, so we're not saying we beat anyone.

*[Next slide]*

### Slide 27 · Recommend for play · 19:05

To wrap up, three things. You can predict playtime, mostly by learning from other players. Popularity is not enough if you care about what people play. And new games need their own model.

We do have limits. One country, no dates, one data split, and sampled ranking tests. And none of this proves cause and effect.

But if you run a game store: don't recommend what people will buy. Recommend what they'll play. Thanks for watching!

*[Stop recording]*

---

## If you run over time

Cut in this order:

1. Slide 16: say only the LightGBM and LambdaRank lines.
2. Slide 25: skip the last paragraph.
3. Slide 14: mention the three mistakes in one sentence each.

Don't cut slide 21 or the BPR explanation on slide 23.
