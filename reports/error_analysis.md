# Error analysis: 10 most confusing validation tickets

Ranked by model confidence among wrong predictions (confident mistakes).

## Category

| # | Text | True | Predicted | Conf. |
|---|---|---|---|---|
| 1 | hey, i cannot access the reports page, it shwos an error also i want to change the email address on my account i would appreciate a quick fix regards | Technical | Account | 0.914 |
| 2 | i want to know more about your enteprrise plans also how long does international delivery take please look into it soon looking forward to your reply | General | Shipping | 0.888 |
| 3 | to whom it may concern, i forgot my password and the reset email never arirves also the courier marked my parcel as delivered but i nveer got it | Account | Shipping | 0.829 |
| 4 | hi, i have a suggestion for a new feature also the export to csv feature is not working just curious please advise | General | Technical | 0.789 |
| 5 | hi, i canont access my account settnigs page also i want to return an item i received yesetrday just wondering please help | Account | Shipping | 0.719 |
| 6 | i keep getting erorr 500 when i upload a file also i need a refund for the order i cancelled last week i need this fixed immediately thakns | Technical | Billing | 0.634 |
| 7 | i have a suggestion for a new feature also i cannot access my account settings page whenever you get a chance please advise | General | Account | 0.626 |
| 8 | good morning, i cannot acecss my invoice from the billing page also the search bar shows no results even for items that exist this has been happening for a few days thanks | Billing | Technical | 0.616 |
| 9 | dear support, notifications are not arriving on my phone also my account was locked atfer too many login attempts this is an emergency regards | Technical | Account | 0.588 |
| 10 | hello support, my verification code is not working also the searhc bar shosw no results even for items that exist it is quite annoying please help | Account | Technical | 0.542 |

**Why (guesses):** (1) Most confident errors are *multi-issue tickets* ("... also ..."): the bag-of-words model sees words from two categories and the second clause often wins. (2) *General* feedback/suggestion tickets share generic words ("feature", "plan") with Technical/Shipping. (3) Typos ("shwos", "arirves") produce unseen tokens, so key evidence is lost; word n-grams cannot recover them.

## Priority

| # | Text | True | Predicted | Conf. |
|---|---|---|---|---|
| 1 | hello, i cannot access my account settings page this has been happening for a few days regards | High | Medium | 0.867 |
| 2 | please merge my two accounts into one i have tried twice already thank you | Low | Medium | 0.831 |
| 3 | hey, i cannto access the reports page, it shows an error it is quite annoying thank you | Low | Medium | 0.825 |
| 4 | hello support, please delete my account and all my personal data whenever you get a chance please advise | High | Low | 0.821 |
| 5 | hello, the export to csv feature is not worknig this is blocking my whole team | Medium | High | 0.775 |
| 6 | to whom it may concern, how can i contact the sales team please look into it soon please help | Low | Medium | 0.765 |
| 7 | how can i contact the sales team i woudl appreciate a quick fix please advise | Low | Medium | 0.695 |
| 8 | why was i charged a late fee when i paid on time i am losing money every hour | Medium | High | 0.681 |
| 9 | hello support, the sync between my devices stopped working it is quite annoying | Low | Medium | 0.679 |
| 10 | hi team, the page layout is broken on my browser whenever you get a chance regards | Medium | Low | 0.671 |

**Why (guesses):** (1) Priority depends mostly on a short urgency phrase, and ~20% of tickets in this dataset have an urgency phrase that disagrees with the label (label noise), so some errors are not fixable. (2) Tickets with *no* urgency phrase fall back to category priors. (3) "Medium" phrases ("quite annoying", "tried twice") overlap semantically with Low/High, and TF-IDF cannot judge intensity.

