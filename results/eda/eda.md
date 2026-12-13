# Exploratory data analysis

Pixel statistics are on the 0..1 scale, over the training set, per channel.

| Dataset | Image | Train | Test | Train class counts (min-max) | Test class counts (min-max) | Pixel mean | Pixel std |
|---|---|---|---|---|---|---|---|
| mnist | 28x28x1 | 60,000 | 10,000 | 5,421-6,742 | 892-1,135 | 0.131 | 0.308 |
| fashion_mnist | 28x28x1 | 60,000 | 10,000 | 6,000-6,000 | 1,000-1,000 | 0.286 | 0.353 |
| cifar10 | 32x32x3 | 50,000 | 10,000 | 5,000-5,000 | 1,000-1,000 | 0.491, 0.482, 0.447 | 0.247, 0.243, 0.262 |

Class counts per dataset (train):

- mnist: 0 5,923, 1 6,742, 2 5,958, 3 6,131, 4 5,842, 5 5,421, 6 5,918, 7 6,265, 8 5,851, 9 5,949
- fashion_mnist: T-shirt 6,000, Trouser 6,000, Pullover 6,000, Dress 6,000, Coat 6,000, Sandal 6,000, Shirt 6,000, Sneaker 6,000, Bag 6,000, Boot 6,000
- cifar10: plane 5,000, car 5,000, bird 5,000, cat 5,000, deer 5,000, dog 5,000, frog 5,000, horse 5,000, ship 5,000, truck 5,000
