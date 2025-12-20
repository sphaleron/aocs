# Conventions

In the book:
- rotations are passive (same abstract object represented in different frame)
  - opposite matrices from scipy.spatial.transform
- quaternion scalar component is last
- axis-angle to quaternion relation is the same as in scipy.spatial.transform
  - matrix - quaternion relation is different
- rotations composition in Python corresponds to **cdot** product of the book
  - the book has opposite convention for matrices, so there it is **cross** product
