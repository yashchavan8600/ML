# B4 - Gradient descent: find the minimum of y = (x + 3)^2

x = 2.0
learning_rate = 0.1
iterations = 100

for i in range(iterations):
    gradient = 2 * (x + 3)
    x = x - learning_rate * gradient

y = (x + 3) ** 2

print("Minimum value of x:", round(x, 6))
print("Minimum value of y:", round(y, 10))

# Sample output
#   Minimum value of x: -3.0
#   Minimum value of y: 0.0
#
# Output explained:
# - y = (x + 3)^2 is never negative and equals 0 only at x = -3, so the true
#   minimum is x = -3, y = 0. Gradient descent reached it.
# - Each step multiplies the distance from -3 by 0.8 (it shrinks by 20%),
#   so after 100 steps the error is far too small to show when rounded.
#
# Theory
# - Gradient descent finds a minimum of a function by repeatedly taking a
#   small step downhill, in the direction opposite to the slope.
# - Update rule: x_new = x - learning_rate * dy/dx
#   Here y = (x + 3)^2, so dy/dx = 2 * (x + 3).
# - Learning rate is the step size. Too small and it needs many steps; too
#   large and it overshoots and can bounce around or diverge. For this
#   function it converges for any learning rate between 0 and 1.
# - Starting at x = 2, the first steps are 2 -> 1 -> 0.2 -> -0.44 -> ...,
#   getting closer to -3 every time.
# - (x + 3)^2 is convex (bowl-shaped), so its only local minimum is also the
#   global minimum. On a function with several dips, gradient descent can
#   get stuck in a local minimum that is not the lowest point.
#
# Time complexity
# - O(k) for k iterations (here k = 100); each step is O(1).
#
# Space complexity
# - O(1): only x and a few numbers are kept.
